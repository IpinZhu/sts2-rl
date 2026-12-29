using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Headless;

namespace Sts2RlBridge;

[ModInitializer(nameof(Init))]
public static class ModEntry
{
    static bool _initialized;

    public static void Init()
    {
        if (_initialized) return;
        _initialized = true;

        try
        {
            string modDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location) ?? ".";
            string vocabPath = Path.Combine(modDir, "vocab.txt");
            Vocab.Load(vocabPath);
            RewardsFlow.LoadNoDownside(Path.Combine(modDir, "no_downside_relics.txt"));
            Observation.FormatOverride = Observation.FormatIron2; // Format 28 matching Unified-128x4
            Observation.RouteSummary = true;
            Observation.Privileged = false;
            Observation.FutureContent = false;
            Observation.CanonicalDraw = false;

            var harmony = new Harmony("sts2rl.livebridge");
            PatchPostfix(harmony, typeof(NRun), nameof(NRun._Ready), nameof(OnRunReady));
            PatchPostfix(harmony, typeof(NRun), nameof(NRun._Process), nameof(OnRunProcess));
            PatchPostfix(harmony, typeof(NGame), nameof(NGame._Input), nameof(OnGameInput));
            PatchPostfix(harmony, typeof(NGame), nameof(NGame._ExitTree), nameof(OnGameExit));

            // Read-only Format-28 observation parity hooks (identical to Sts2Headless, zero gameplay change)
            try { Observation.DrawTop.Install(harmony); } catch (Exception ex) { Log.Warn($"[Sts2RlBridge] DrawTop hook skipped: {ex.Message}"); }
            try { Observation.RawPreview.Install(harmony); } catch (Exception ex) { Log.Warn($"[Sts2RlBridge] RawPreview hook skipped: {ex.Message}"); }
            InstallCardSelectHooks(harmony);

            LiveBridgeRuntime.EnsureStarted();
            Log.Info($"[Sts2RlBridge] Initialized & Harmony hooks installed (vocab={Vocab.Count}, path={vocabPath})");
        }
        catch (Exception ex)
        {
            Log.Error($"[Sts2RlBridge] Init failed: {ex}");
        }
    }

    static void InstallCardSelectHooks(Harmony harmony)
    {
        try
        {
            var preSel = new HarmonyMethod(typeof(ModEntry), nameof(OnCardSelectCmd));
            foreach (var m in typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static))
            {
                if (m.ContainsGenericParameters) continue;
                if (m.Name.StartsWith("FromHand", StringComparison.Ordinal)
                    || m.Name.StartsWith("FromDeck", StringComparison.Ordinal)
                    || m.Name.StartsWith("FromCombatPile", StringComparison.Ordinal)
                    || m.Name.StartsWith("FromSimpleGrid", StringComparison.Ordinal)
                    || m.Name == nameof(CardSelectCmd.FromChooseACardScreen))
                {
                    harmony.Patch(m, prefix: preSel);
                }
            }
            var potUse = AccessTools.Method(typeof(PotionModel), nameof(PotionModel.OnUseWrapper));
            if (potUse != null)
            {
                harmony.Patch(
                    potUse,
                    prefix: new HarmonyMethod(typeof(ModEntry), nameof(OnPotionStart)),
                    postfix: new HarmonyMethod(typeof(ModEntry), nameof(OnPotionWrap)));
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[Sts2RlBridge] CardSelect/Potion hooks skipped: {ex.Message}");
        }
    }

    static void OnCardSelectCmd(object[] __args, MethodBase __originalMethod)
    {
        try
        {
            var prefs = __args.OfType<CardSelectorPrefs>().FirstOrDefault();
            var ps = __originalMethod.GetParameters();
            int si = Array.FindIndex(ps, q => q.Name == "source");
            var src = si >= 0 && si < __args.Length ? __args[si] as AbstractModel : null;
            var ench = __args.OfType<EnchantmentModel>().FirstOrDefault();
            string? promptTable = prefs.Prompt?.LocTable;
            string? promptKey = prefs.Prompt?.LocEntryKey;
            if (promptKey == null && __originalMethod.Name == nameof(CardSelectCmd.FromHandForUpgrade))
            {
                promptTable = "card_selection";
                promptKey = "TO_UPGRADE";
            }
            LiveBridgeRuntime.ActiveSelectInfo = new CardSelectInfo
            {
                PromptTable = promptTable,
                PromptKey = promptKey,
                Method = __originalMethod.Name,
                Enchantment = ench,
                Source = src,
            };
        }
        catch { }
    }

    static void OnPotionStart(PotionModel __instance) => AgentCardSelector.UsingPotion = __instance;

    static void OnPotionWrap(PotionModel __instance, ref Task __result) => __result = TrackPotionAsync(__instance, __result);

    static async Task TrackPotionAsync(PotionModel p, Task t)
    {
        try { await t; }
        finally { if (AgentCardSelector.UsingPotion == p) AgentCardSelector.UsingPotion = null; }
    }

    static void PatchPostfix(Harmony harmony, Type targetType, string methodName, string postfixName)
    {
        var target = AccessTools.Method(targetType, methodName);
        if (target == null)
        {
            Log.Warn($"[Sts2RlBridge] Hook target not found: {targetType.Name}.{methodName}");
            return;
        }
        var post = new HarmonyMethod(typeof(ModEntry), postfixName);
        harmony.Patch(target, postfix: post);
    }

    static void OnRunReady(NRun __instance) => LiveBridgeRuntime.OnRunReady(__instance);
    static void OnRunProcess(NRun __instance, double delta) => LiveBridgeRuntime.Tick(__instance, delta);
    static void OnGameInput(InputEvent inputEvent) => LiveBridgeRuntime.OnInput(inputEvent);
    static void OnGameExit() => LiveBridgeRuntime.Shutdown();
}

/// <summary>
/// Pure-C# runtime controller driven by Harmony postfixes on NRun._Process and NGame._Input
/// (zero custom Godot Node subclasses -> guaranteed execution without Godot.NET.Sdk).
/// </summary>
public static class LiveBridgeRuntime
{
    static readonly double[] Speeds = { 0.35, 0.15, 0.80 };

    static readonly RunSession _runStub = new();
    static readonly LiveDecisionBuilder _builder = new();
    static LiveClient? _client;
    static LiveHud? _hud;
    static bool _combatHooked;

    static bool _autoPlay;
    static bool _stepRequested;
    static int _speedIdx;
    static double _pollAccum;
    static double _cooldown;

    static string _lastStateKey = "";
    static AdviceResponse? _currentAdvice;
    static string _note = "";
    static long _lastActedSeq = -1;

    /// <summary>Latest read-only metadata captured from CardSelectCmd.* before opening UI.</summary>
    public static CardSelectInfo? ActiveSelectInfo { get; set; }

    public static void EnsureStarted()
    {
        _client ??= new LiveClient("127.0.0.1", 18528);
        if (!_combatHooked)
        {
            try
            {
                CombatManager.Instance.CombatWon += OnCombatWon;
                _combatHooked = true;
            }
            catch { }
        }
    }

    public static void Shutdown()
    {
        try
        {
            if (_combatHooked) CombatManager.Instance.CombatWon -= OnCombatWon;
        }
        catch { }
        _combatHooked = false;
        _client?.Dispose();
        _client = null;
    }

    static void OnCombatWon(CombatRoom _) => UiFlows.CombatsWon++;

    public static void OnRunReady(NRun runNode)
    {
        EnsureStarted();
        UiFlows.CombatsWon = 0;
        _builder.Reset();
        ActiveSelectInfo = null;
        AgentCardSelector.UsingPotion = null;
        _runStub.Steps = 0;
        _lastStateKey = "";
        _currentAdvice = null;
        _lastActedSeq = -1;
        _stepRequested = false;
        _note = "";
        _client?.ClearLatest();
        EnsureHudMounted(runNode);
        Log.Info("[Sts2RlBridge] Run started -> HUD mounted. Hotkeys: F8=Auto, F9=Step, F6=Speed, F7=HUD.");
    }

    static void EnsureHudMounted(NRun runNode)
    {
        if (_hud != null && GodotObject.IsInstanceValid(_hud.Root) && _hud.Root.IsInsideTree())
            return;
        try
        {
            _hud = new LiveHud();
            runNode.AddChild(_hud.Root);
        }
        catch (Exception ex)
        {
            Log.Error($"[Sts2RlBridge] Failed to mount HUD: {ex}");
        }
    }

    public static void OnInput(InputEvent @event)
    {
        if (@event is not InputEventKey { Pressed: true, Echo: false } key) return;
        switch (key.Keycode)
        {
            case Key.F8:
                _autoPlay = !_autoPlay;
                _note = _autoPlay ? "自动代打已开启" : "已切回仅建议模式";
                Log.Info($"[Sts2RlBridge] AutoPlay={_autoPlay}");
                break;
            case Key.F9:
                _stepRequested = true;
                _note = "请求执行一步...";
                break;
            case Key.F7:
                if (_hud != null) _hud.Visible = !_hud.Visible;
                break;
            case Key.F6:
                _speedIdx = (_speedIdx + 1) % Speeds.Length;
                _note = $"自动间隔改为 {Speeds[_speedIdx]:F2}s";
                break;
        }
    }

    public static void Tick(NRun runNode, double delta)
    {
        EnsureStarted();
        EnsureHudMounted(runNode);
        if (_hud == null || _client == null) return;

        if (_cooldown > 0) _cooldown = Math.Max(0, _cooldown - delta);
        _pollAccum += delta;
        if (_pollAccum < 0.12) return;
        _pollAccum = 0;

        BuiltDecision? built = null;
        try
        {
            built = _builder.TryBuild(_runStub);
        }
        catch (Exception ex)
        {
            _note = "读取局面异常: " + ex.Message;
            Log.Warn($"[Sts2RlBridge] TryBuild error: {ex}");
        }

        if (built == null)
        {
            _currentAdvice = null;
            _lastStateKey = "";
            _hud.UpdateView(_client.IsConnected, _autoPlay, Speeds[_speedIdx], _client.StatusNote, "等待可决策局面（动画/菜单中）", null);
            return;
        }

        if (built.AutoImmediate && built.Decision.Choices.Count == 1)
        {
            var synthetic = new AdviceResponse
            {
                Action = 0,
                Model = "Unified-128x4",
                Top = new List<TopCandidate> { new() { Index = 0, Label = built.Decision.Choices[0].Label, Prob = 1.0f } },
            };
            _currentAdvice = synthetic;
            _hud.UpdateView(_client.IsConnected, _autoPlay, Speeds[_speedIdx], _note, built.ScreenSummary, synthetic);
            if ((_autoPlay || _stepRequested) && _cooldown <= 0)
            {
                ExecuteChoice(built.Decision, 0);
            }
            return;
        }

        byte[] frameBytes;
        try
        {
            var obs = Observation.Build(_runStub, built.Decision, labels: true);
            frameBytes = obs.Serialize();
        }
        catch (Exception ex)
        {
            _note = "编码异常: " + ex.Message;
            Log.Warn($"[Sts2RlBridge] Observation.Build error: {ex}");
            _hud.UpdateView(_client.IsConnected, _autoPlay, Speeds[_speedIdx], _note, built.ScreenSummary, null);
            return;
        }

        string stateKey = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(frameBytes));
        if (stateKey != _lastStateKey)
        {
            _lastStateKey = stateKey;
            _currentAdvice = null;
            _client.Submit(stateKey, frameBytes);
        }

        if (_client.TryGetLatest(stateKey, out var advice, out long seq) && advice != null)
        {
            _currentAdvice = advice;
            string note = string.IsNullOrEmpty(advice.Error) ? _note : advice.Error!;
            _hud.UpdateView(_client.IsConnected, _autoPlay, Speeds[_speedIdx], note, built.ScreenSummary, advice);

            if ((_autoPlay || _stepRequested) && _cooldown <= 0 && seq != _lastActedSeq)
            {
                int act = advice.Action;
                if (act >= 0 && act < built.Decision.Choices.Count)
                {
                    _lastActedSeq = seq;
                    ExecuteChoice(built.Decision, act);
                }
            }
        }
        else
        {
            _hud.UpdateView(_client.IsConnected, _autoPlay, Speeds[_speedIdx], _client.StatusNote, built.ScreenSummary, _currentAdvice);
        }
    }

    static void ExecuteChoice(Decision d, int index)
    {
        _stepRequested = false;
        _cooldown = Speeds[_speedIdx];
        try
        {
            var choice = d.Choices[index];
            _note = "执行: " + choice.Label;
            _runStub.Steps++;
            var task = choice.Run();
            if (task != null && !task.IsCompleted)
            {
                TaskHelper.RunSafely(task);
            }
            _lastStateKey = "";
            _client?.ClearLatest();
        }
        catch (Exception ex)
        {
            _note = "执行失败: " + ex.Message;
            Log.Warn($"[Sts2RlBridge] ExecuteChoice({index}) failed: {ex}");
        }
    }
}

using System.Collections;
using System.Diagnostics;
using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

namespace Sts2RlBridge;

public sealed record BuiltDecision(Decision Decision, string ScreenSummary, bool AutoImmediate = false);

/// <summary>Inspects the live STS2 v0.115.0 scene tree and builds Format-28 Decisions with live UI callbacks.</summary>
public sealed class LiveDecisionBuilder
{
    const BindingFlags Priv = BindingFlags.NonPublic | BindingFlags.Instance;
    static readonly HashSet<string> ExcludedEventOptions = new() { "TRIAL.pages.REJECT.options.DOUBLE_DOWN" };

    int _leftShopFloor = -1;
    int _shopOpenRequestedFloor = -1;
    RewardsSet? _trackedRewardsSet;
    readonly HashSet<Reward> _skippedRewards = new(ReferenceEqualityComparer.Instance);
    Reward? _lastOpenedOverlayReward;
    bool _sawRewardSubOverlay;
    long _lastOpenedOverlayTicks;

    public void Reset()
    {
        _leftShopFloor = -1;
        _shopOpenRequestedFloor = -1;
        _trackedRewardsSet = null;
        _skippedRewards.Clear();
        _lastOpenedOverlayReward = null;
        _sawRewardSubOverlay = false;
        _lastOpenedOverlayTicks = 0;
    }

    static FieldInfo? FindField(Type? t, string name)
    {
        for (; t != null; t = t.BaseType)
        {
            var f = t.GetField(name, Priv | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (f != null) return f;
        }
        return null;
    }

    static PropertyInfo? FindProp(Type? t, string name)
    {
        for (; t != null; t = t.BaseType)
        {
            var p = t.GetProperty(name, Priv | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (p != null) return p;
        }
        return null;
    }

    static T? Field<T>(object obj, string name) where T : class
        => FindField(obj.GetType(), name)?.GetValue(obj) as T;

    static T? FieldBase<T>(object obj, Type decl, string name) where T : class
        => FindField(decl, name)?.GetValue(obj) as T;

    static TVal FieldVal<TVal>(object obj, string name, TVal fallback = default!) where TVal : struct
    {
        var v = FindField(obj.GetType(), name)?.GetValue(obj);
        return v is TVal tv ? tv : fallback;
    }

    static TVal PropVal<TVal>(object obj, string name, TVal fallback = default!) where TVal : struct
    {
        var v = FindProp(obj.GetType(), name)?.GetValue(obj);
        return v is TVal tv ? tv : fallback;
    }

    static MethodInfo? Method(object obj, string name, int paramCount = -1)
    {
        for (Type? t = obj.GetType(); t != null; t = t.BaseType)
        {
            var m = t.GetMethods(Priv | BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly)
                .FirstOrDefault(x => x.Name == name && (paramCount < 0 || x.GetParameters().Length == paramCount));
            if (m != null) return m;
        }
        return null;
    }

    static void Invoke(object obj, string name, params object?[] args)
    {
        var m = Method(obj, name, args.Length);
        m?.Invoke(obj, args);
    }

    static string CardTitle(CardModel c)
    {
        try
        {
            string t = c.Title;
            if (!string.IsNullOrWhiteSpace(t)) return c.CurrentUpgradeLevel > 0 && !t.EndsWith("+") ? t + "+" : t;
        }
        catch { }
        return c.Id.Entry + (c.CurrentUpgradeLevel > 0 ? "+" : "");
    }

    static string ModelTitle(AbstractModel? m, string fallback = "")
    {
        if (m == null) return fallback;
        try
        {
            if (m is CardModel cm) return CardTitle(cm);
            var p = m.GetType().GetProperty("Title");
            var val = p?.GetValue(m);
            if (val is MegaCrit.Sts2.Core.Localization.LocString ls)
            {
                string s = ls.GetFormattedText();
                if (!string.IsNullOrWhiteSpace(s)) return StripRich(s);
            }
            else if (val is string str && !string.IsNullOrWhiteSpace(str))
            {
                return StripRich(str);
            }
        }
        catch { }
        return m.Id.Entry;
    }

    static string StripRich(string s)
    {
        var sb = new System.Text.StringBuilder(s.Length);
        bool inTag = false;
        foreach (char ch in s)
        {
            if (ch == '[') { inTag = true; continue; }
            if (ch == ']') { inTag = false; continue; }
            if (!inTag && ch != '\n' && ch != '\r') sb.Append(ch);
        }
        return sb.ToString().Trim();
    }

    static string TargetLabel(Creature? t)
    {
        if (t == null) return "";
        if (t.IsPlayer) return " → 自己";
        return $" → {ModelTitle(t.Monster, t.Monster?.Id.Entry ?? "敌人")}";
    }

    static IEnumerable<Node> WalkDescendants(Node root)
    {
        foreach (Node ch in root.GetChildren())
        {
            yield return ch;
            foreach (Node sub in WalkDescendants(ch)) yield return sub;
        }
    }

    public BuiltDecision? TryBuild(RunSession runStub)
    {
        runStub.Selecting = null;
        runStub.SelectedIndices = Array.Empty<int>();
        RewardsFlow.Pending = null;
        RewardsFlow.ActiveSet = null;
        RewardsFlow.ActiveChoice = null;
        FakeScreens.CrystalSphere = null;

        var runNode = NRun.Instance;
        if (runNode == null || !GodotObject.IsInstanceValid(runNode)) return null;
        var state = RunManager.Instance.DebugOnlyGetState();
        if (state == null || state.Players.Count == 0 || state.IsGameOver) return null;

        // Pause cleanly while user has settings/deck/pause capstone screen open or actions are mid-execution
        if (NCapstoneContainer.Instance is { InUse: true }) return null;
        if (RunManager.Instance.ActionExecutor is { IsRunning: true }) return null;

        var me = state.Players[0];
        if (me.Creature.IsDead) return null;

        // 1. Active modal overlays (card rewards / card selection / bundles / relics / minigame) take top priority
        var overlayStack = NOverlayStack.Instance;
        IOverlayScreen? topOverlay = (overlayStack != null && overlayStack.ScreenCount > 0) ? overlayStack.Peek() : null;
        if (overlayStack != null && topOverlay != null)
        {
            var overlays = Field<List<IOverlayScreen>>(overlayStack, "_overlays");
            var underlyingRewards = overlays?.OfType<NRewardsScreen>().LastOrDefault();
            if (underlyingRewards != null)
            {
                RewardsFlow.ActiveSet = Field<RewardsSet>(underlyingRewards, "_rewardsSet");
                if (topOverlay is not NRewardsScreen)
                    _sawRewardSubOverlay = true;
            }

            BuiltDecision? modal = topOverlay switch
            {
                NCardRewardSelectionScreen crs => BuildCardReward(crs, state),
                NChooseACardSelectionScreen cac => BuildChooseACard(cac, runStub, state),
                NChooseABundleSelectionScreen cab => BuildChooseABundle(cab, state),
                NCardGridSelectionScreen grid => BuildGridSelect(grid, runStub, state),
                NChooseARelicSelection crel => BuildChooseRelic(crel, state),
                NCrystalSphereScreen cs => BuildCrystalSphere(cs, state),
                _ => null,
            };
            if (topOverlay is not (NChooseACardSelectionScreen or NCardGridSelectionScreen))
                LiveBridgeRuntime.ActiveSelectInfo = null;
            if (modal != null || topOverlay is not NRewardsScreen)
                return modal;
        }

        // 2. Map screen (takes priority over underlying NRewardsScreen & completed rooms once opened!)
        var mapScreen = NMapScreen.Instance;
        if (mapScreen != null && GodotObject.IsInstanceValid(mapScreen) && mapScreen.IsOpen)
        {
            LiveBridgeRuntime.ActiveSelectInfo = null;
            if (!mapScreen.IsTravelEnabled || mapScreen.IsTraveling || FieldVal<bool>(mapScreen, "_isInputDisabled"))
                return null;
            return BuildMap(mapScreen, me, state);
        }

        // 3. Rewards screen (only when map is not open on top of it)
        if (topOverlay is NRewardsScreen rew)
        {
            LiveBridgeRuntime.ActiveSelectInfo = null;
            return BuildRewards(rew, me, state);
        }

        // 4. Combat hand selection mode
        var hand = NPlayerHand.Instance;
        if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
        {
            return BuildHandSelect(hand, runStub, me, state);
        }
        LiveBridgeRuntime.ActiveSelectInfo = null;

        // 5. Active combat play phase (or post-combat proceed button)
        if (CombatManager.Instance.IsInProgress && me.PlayerCombatState is { } pcs)
        {
            if (pcs.Phase != PlayerTurnPhase.Play) return null;
            if (hand != null && GodotObject.IsInstanceValid(hand) && (hand.InCardPlay || FieldVal<bool>(hand, "_isDisabled"))) return null;
            return BuildCombat(me, pcs, state);
        }
        if (!CombatManager.Instance.IsInProgress
            && NCombatRoom.Instance is { } cRoom && GodotObject.IsInstanceValid(cRoom)
            && cRoom.ProceedButton is { IsEnabled: true } cProc && cProc.IsVisibleInTree())
        {
            var pd = new Decision(DecisionKind.Rewards) { Context = "战斗结束" };
            pd.Add(ActionKind.Leave, "继续前进", () =>
            {
                cProc.ForceClick();
                return Task.CompletedTask;
            });
            return new BuiltDecision(pd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 战斗结束", AutoImmediate: true);
        }

        // 6. Out-of-combat rooms (each room handles its own proceed button so animations aren't interrupted)
        if (NEventRoom.Instance is { } evRoom && GodotObject.IsInstanceValid(evRoom))
            return BuildEvent(evRoom, me, state);

        if (NRestSiteRoom.Instance is { } restRoom && GodotObject.IsInstanceValid(restRoom))
            return BuildRestSite(restRoom, me, state);

        if (NMerchantRoom.Instance is { } shopRoom && GodotObject.IsInstanceValid(shopRoom))
            return BuildShop(shopRoom, me, state);

        if (runNode.TreasureRoom is { } trRoom && GodotObject.IsInstanceValid(trRoom))
            return BuildTreasure(trRoom, me, state);

        return null;
    }

    // ------------------------------------------------------------ Combat

    BuiltDecision BuildCombat(Player me, PlayerCombatState pcs, RunState state)
    {
        var cs = me.Creature.CombatState!;
        var d = new Decision(DecisionKind.Combat) { Context = $"第 {pcs.TurnNumber} 回合" };
        var targets = new List<Creature?> { null };
        targets.AddRange(cs.Creatures.Where(c => c.IsAlive));

        foreach (CardModel c in PileType.Hand.GetPile(me).Cards)
        {
            if (!c.CanPlay(out _, out _)) continue;
            foreach (var t in targets)
            {
                if (c.CanPlayTargeting(t))
                {
                    var card = c;
                    var target = t;
                    d.Add(ActionKind.PlayCard, $"出 {CardTitle(card)}{TargetLabel(target)}", () =>
                    {
                        card.TryManualPlay(target);
                        return Task.CompletedTask;
                    }, a: card, b: target);
                }
            }
        }

        foreach (var p in UsablePotions(me, inCombat: true))
        {
            foreach (var t in targets)
            {
                if (p.IsValidTarget(t))
                {
                    var pot = p;
                    var target = t;
                    d.Add(ActionKind.UsePotion, $"用 {ModelTitle(pot)}{TargetLabel(target)}", () =>
                    {
                        pot.EnqueueManualUse(target);
                        return Task.CompletedTask;
                    }, a: pot, b: target);
                }
            }
        }

        int turn = pcs.TurnNumber;
        d.Add(ActionKind.EndTurn, "结束回合", () =>
        {
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(me, turn));
            return Task.CompletedTask;
        });

        string roomTag = state.CurrentRoom is CombatRoom cr
            ? cr.RoomType switch { RoomType.Boss => "Boss战", RoomType.Elite => "精英战", _ => "普通战" }
            : "战斗";
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · {roomTag} T{pcs.TurnNumber}");
    }

    static IEnumerable<PotionModel> UsablePotions(Player me, bool inCombat) =>
        me.CanUseOrRemovePotions && !me.Creature.IsDead
            ? me.Potions.Where(p => !p.IsQueued && p.PassesCustomUsabilityCheck &&
                                    (p.Usage == PotionUsage.AnyTime || (inCombat && p.Usage == PotionUsage.CombatOnly)))
            : Enumerable.Empty<PotionModel>();

    static void AddOutOfCombatPotions(Decision d, Player me)
    {
        foreach (var p in UsablePotions(me, inCombat: false))
        {
            if (p.IsValidTarget(me.Creature) || p.IsValidTarget(null))
            {
                var pot = p;
                d.Add(ActionKind.UsePotion, "用 " + ModelTitle(pot), () =>
                {
                    pot.EnqueueManualUse(null);
                    return Task.CompletedTask;
                }, a: pot);
            }
        }
    }

    static void AddPotionDiscards(Decision d, Player me)
    {
        if (!me.CanUseOrRemovePotions) return;
        var slots = me.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            if (slots[i] is { IsQueued: false } p)
            {
                uint slot = (uint)i;
                var pot = p;
                d.Add(ActionKind.DiscardPotion, "丢弃 " + ModelTitle(pot), () =>
                {
                    RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                        new DiscardPotionGameAction(me, slot, CombatManager.Instance.IsInProgress));
                    return Task.CompletedTask;
                }, a: pot);
            }
        }
    }

    // ------------------------------------------------------------ Hand Selection

    BuiltDecision? BuildHandSelect(NPlayerHand hand, RunSession runStub, Player me, RunState state)
    {
        var prefs = FieldVal<CardSelectorPrefs>(hand, "_prefs");
        var selectedList = Field<List<CardModel>>(hand, "_selectedCards") ?? new List<CardModel>();
        var filter = Field<Func<CardModel, bool>>(hand, "_currentSelectionFilter");
        var holders = hand.ActiveHolders.ToList();
        var options = new List<CardModel>();
        var holderByCard = new Dictionary<CardModel, NHandCardHolder>(ReferenceEqualityComparer.Instance);
        foreach (var h in holders)
        {
            if (h.CardModel is { } cm && (filter == null || filter(cm) || selectedList.Contains(cm)))
            {
                options.Add(cm);
                holderByCard[cm] = h;
            }
        }
        // Include already-selected cards moved to selected container
        foreach (var sc in selectedList)
            if (!options.Contains(sc)) options.Add(sc);

        if (options.Count == 0 && selectedList.Count == 0) return null;

        var selectedIdx = new List<int>();
        for (int i = 0; i < options.Count; i++)
            if (selectedList.Contains(options[i])) selectedIdx.Add(i);

        var hooked = LiveBridgeRuntime.ActiveSelectInfo;
        string method = (hooked != null && hooked.Method.StartsWith("FromHand", StringComparison.Ordinal))
            ? hooked.Method
            : "FromHand";
        string? promptTable = prefs.Prompt?.LocTable ?? hooked?.PromptTable;
        string? promptKey = prefs.Prompt?.LocEntryKey ?? hooked?.PromptKey;
        if (promptKey == "TO_UPGRADE" && method == "FromHand") method = "FromHandForUpgrade";
        bool upgradeAny = method.Contains("ForUpgrade", StringComparison.Ordinal) || promptKey == "TO_UPGRADE";

        runStub.Selecting = new PendingCardChoice
        {
            Options = options,
            Min = prefs.MinSelect,
            Max = prefs.MaxSelect,
            Cancelable = prefs.Cancelable,
            Info = new CardSelectInfo
            {
                PromptTable = promptTable,
                PromptKey = promptKey,
                Source = hooked?.Source,
                Enchantment = hooked?.Enchantment,
                Method = method,
            },
        };
        runStub.SelectedIndices = selectedIdx;

        var d = new Decision(DecisionKind.CardSelect) { Selected = selectedList.Count, Context = "手牌选择" };
        bool canAddMore = selectedList.Count < Math.Min(prefs.MaxSelect, options.Count);
        if (canAddMore)
        {
            foreach (var c in options)
            {
                if (selectedList.Contains(c)) continue;
                if (!holderByCard.TryGetValue(c, out var holder)) continue;
                var hCap = holder;
                d.Add(ActionKind.SelectCard, "选 " + CardTitle(c), () =>
                {
                    Invoke(hand, "OnHolderPressed", hCap);
                    return Task.CompletedTask;
                }, a: c, b: upgradeAny ? Observation.UpgradedCopy(c) : null);
            }
        }
        if (selectedList.Count >= prefs.MinSelect)
        {
            d.Add(ActionKind.ConfirmSelection, "确认手牌选择", () =>
            {
                Invoke(hand, "OnSelectModeConfirmButtonPressed", (object?)null);
                return Task.CompletedTask;
            });
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 战斗选牌");
    }

    // ------------------------------------------------------------ Overlay: Card Reward

    BuiltDecision? BuildCardReward(NCardRewardSelectionScreen screen, RunState state)
    {
        var options = Field<IReadOnlyList<CardCreationResult>>(screen, "_options");
        var extras = Field<IReadOnlyList<CardRewardAlternative>>(screen, "_extraOptions");
        if (options == null) return null;

        // Wait until opening anti-misclick guard finishes
        if (options.Count > 0)
        {
            var firstHolder = screen.GetCardHolder(options[0].Card);
            if (firstHolder != null && !FieldVal<bool>(firstHolder, "_isClickable", true))
                return null;
        }

        RewardsFlow.ActiveChoice = _lastOpenedOverlayReward;
        RewardsFlow.ActiveAttempted = _skippedRewards;
        var d = new Decision(DecisionKind.CardReward) { Context = "卡牌奖励" };
        // Exact Format-28 parity (RunSession.CardRewardDecision): expose sibling unclaimed rewards
        if (RewardsFlow.ActiveSet is { } rSet)
        {
            foreach (var r in RewardsFlow.Unclaimed(rSet, RewardsFlow.ActiveAttempted, RewardsFlow.ActiveChoice))
            {
                d.Shown.Add((r, Zone.Offer, 0));
                if (r is CardReward other)
                {
                    var oz = Observation.RewardZone(rSet, other);
                    foreach (var oc in other.Cards) d.Shown.Add((oc, oz, 0));
                }
            }
        }
        foreach (var opt in options)
        {
            var card = opt.Card;
            d.Add(ActionKind.PickCardReward, "选牌 " + CardTitle(card), () =>
            {
                var holder = screen.GetCardHolder(card);
                if (holder != null) Invoke(screen, "SelectCard", holder);
                return Task.CompletedTask;
            }, a: card);
        }
        if (extras != null)
        {
            for (int i = 0; i < extras.Count; i++)
            {
                int idx = i;
                var alt = extras[i];
                string title = "";
                try { title = StripRich(alt.Title.GetFormattedText()); } catch { }
                if (string.IsNullOrWhiteSpace(title)) title = alt.OptionId;
                string optId = alt.OptionId;
                d.Add(ActionKind.CardRewardAlt, title, () =>
                {
                    // Remember skipped card reward so NRewardsScreen won't re-open it in a loop
                    if (_lastOpenedOverlayReward != null && !optId.Contains("REROLL", StringComparison.OrdinalIgnoreCase))
                    {
                        _skippedRewards.Add(_lastOpenedOverlayReward);
                    }
                    Invoke(screen, "OnAlternateRewardSelected", idx);
                    return Task.CompletedTask;
                }, key: Vocab.Alt(alt.OptionId));
            }
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 战后选牌");
    }

    // ------------------------------------------------------------ Overlay: Choose A Card

    BuiltDecision? BuildChooseACard(NChooseACardSelectionScreen screen, RunSession runStub, RunState state)
    {
        if (FieldVal<bool>(screen, "_screenComplete") || FieldVal<bool>(screen, "_cardSelected")) return null;
        var cards = Field<IReadOnlyList<CardModel>>(screen, "_cards");
        var row = Field<Control>(screen, "_cardRow");
        bool canSkip = FieldVal<bool>(screen, "_canSkip");
        if (cards == null || row == null || cards.Count == 0) return null;

        var holders = WalkDescendants(row).OfType<NCardHolder>().ToList();
        if (holders.Count > 0 && !FieldVal<bool>(holders[0], "_isClickable", true)) return null;

        // Exact Format-28 parity (GameShim.ChooseACardMinSelect + RunSession.CardSelectDecision):
        // FromChooseACardScreen is encoded as DecisionKind.CardSelect, NOT CardReward!
        var hooked = LiveBridgeRuntime.ActiveSelectInfo;
        runStub.Selecting = new PendingCardChoice
        {
            Options = cards,
            Min = canSkip ? 0 : 1,
            Max = 1,
            Cancelable = false,
            Info = new CardSelectInfo
            {
                PromptTable = null,
                PromptKey = null,
                Method = "FromChooseACardScreen",
                Source = hooked?.Source,
            },
        };
        runStub.SelectedIndices = Array.Empty<int>();

        var d = new Decision(DecisionKind.CardSelect) { Selected = 0, Context = "选一张牌" };
        foreach (var card in cards)
        {
            var holder = holders.FirstOrDefault(h => ReferenceEquals(h.CardModel, card));
            if (holder == null) continue;
            var hCap = holder;
            d.Add(ActionKind.SelectCard, "选 " + CardTitle(card), () =>
            {
                Invoke(screen, "SelectHolder", hCap);
                return Task.CompletedTask;
            }, a: card);
        }
        if (canSkip)
        {
            d.Add(ActionKind.ConfirmSelection, "跳过", () =>
            {
                Invoke(screen, "OnSkipButtonReleased", (object?)null);
                return Task.CompletedTask;
            });
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 选一张牌");
    }

    // ------------------------------------------------------------ Overlay: Choose A Bundle

    BuiltDecision? BuildChooseABundle(NChooseABundleSelectionScreen screen, RunState state)
    {
        var preview = Field<Control>(screen, "_bundlePreviewContainer");
        if (preview != null && preview.Visible)
        {
            var confirm = new Decision(DecisionKind.Bundle) { Context = "确认卡包" };
            confirm.Add(ActionKind.ConfirmSelection, "确认卡包", () =>
            {
                Invoke(screen, "ConfirmSelection", (object?)null);
                return Task.CompletedTask;
            });
            return new BuiltDecision(confirm, "确认卡包", AutoImmediate: true);
        }

        var bundles = Field<IReadOnlyList<IReadOnlyList<CardModel>>>(screen, "_bundles");
        var row = Field<Control>(screen, "_bundleRow");
        bool canSkip = FieldVal<bool>(screen, "_canSkip");
        if (bundles == null || row == null) return null;

        var nodes = WalkDescendants(row).OfType<NCardBundle>().ToList();
        var d = new Decision(DecisionKind.Bundle) { Context = "选择卡包" };
        for (int i = 0; i < bundles.Count; i++)
        {
            var bundle = bundles[i];
            if (bundle.Count == 0) continue;
            var bNode = nodes.FirstOrDefault(n => ReferenceEquals(n.Bundle, bundle)) ?? (i < nodes.Count ? nodes[i] : null);
            if (bNode == null) continue;
            Zone z = i == 0 ? Zone.Pack1 : Zone.Pack2;
            foreach (var c in bundle) d.Shown.Add((c, z, 0));
            var nCap = bNode;
            d.Add(ActionKind.PickBundle, $"卡包 {i + 1}: {string.Join("/", bundle.Select(CardTitle))}", () =>
            {
                Invoke(screen, "OnBundleClicked", nCap);
                return Task.CompletedTask;
            }, a: bundle[0], f0: i);
        }
        if (canSkip)
        {
            d.Add(ActionKind.Leave, "跳过", () =>
            {
                Invoke(screen, "OnSkipButtonReleased", (object?)null);
                return Task.CompletedTask;
            });
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 选择卡包");
    }

    // ------------------------------------------------------------ Overlay: Grid Card Selection

    BuiltDecision? BuildGridSelect(NCardGridSelectionScreen screen, RunSession runStub, RunState state)
    {
        // Check if a preview confirmation sub-overlay is open (single/multi upgrade, enchant, transform, deck select)
        foreach (var (containerName, btnName) in new[]
        {
            ("_upgradeSinglePreviewContainer", "_singlePreviewConfirmButton"),
            ("_upgradeMultiPreviewContainer", "_multiPreviewConfirmButton"),
            ("_enchantSinglePreviewContainer", "_singlePreviewConfirmButton"),
            ("_enchantMultiPreviewContainer", "_multiPreviewConfirmButton"),
            ("_previewContainer", "_previewConfirmButton"),
        })
        {
            var c = Field<Control>(screen, containerName);
            if (c != null && c.Visible)
            {
                var btn = Field<NConfirmButton>(screen, btnName);
                if (btn != null && !btn.IsEnabled) return null;
                var cd = new Decision(DecisionKind.CardSelect) { Context = "确认预览" };
                cd.Add(ActionKind.ConfirmSelection, "确认选择", () =>
                {
                    if (btn != null && btn.IsEnabled) btn.ForceClick();
                    else Invoke(screen, "ConfirmSelection", (object?)null);
                    return Task.CompletedTask;
                });
                return new BuiltDecision(cd, "确认牌组选择", AutoImmediate: true);
            }
        }

        var cards = FieldBase<IReadOnlyList<CardModel>>(screen, typeof(NCardGridSelectionScreen), "_cards");
        var selectedSet = Field<HashSet<CardModel>>(screen, "_selectedCards") ?? new HashSet<CardModel>();
        var prefs = FieldVal<CardSelectorPrefs>(screen, "_prefs");
        if (cards == null || cards.Count == 0) return null;

        var selectedIdx = new List<int>();
        for (int i = 0; i < cards.Count; i++)
            if (selectedSet.Contains(cards[i])) selectedIdx.Add(i);

        string screenMethod = screen switch
        {
            NCombatPileCardSelectScreen => "FromCombatPile",
            NDeckUpgradeSelectScreen => "FromDeckForUpgrade",
            NDeckTransformSelectScreen => "FromDeckForTransformation",
            NDeckEnchantSelectScreen => "FromDeckForEnchantment",
            NDeckCardSelectScreen => "FromDeckGeneric",
            _ => "FromSimpleGrid",
        };
        var hooked = LiveBridgeRuntime.ActiveSelectInfo;
        // Prefer exact hooked CardSelectCmd method when consistent with the screen family (e.g. FromDeckForRemoval vs FromDeckGeneric)
        string methodTag = screenMethod;
        if (hooked != null && !string.IsNullOrEmpty(hooked.Method))
        {
            if ((screen is NDeckCardSelectScreen && hooked.Method.StartsWith("FromDeck", StringComparison.Ordinal))
                || (screen is NSimpleCardSelectScreen && hooked.Method.StartsWith("FromSimpleGrid", StringComparison.Ordinal))
                || hooked.Method == screenMethod)
                methodTag = hooked.Method;
        }
        var enchant = (screen is NDeckEnchantSelectScreen ? Field<EnchantmentModel>(screen, "_enchantment") : null) ?? hooked?.Enchantment;
        string? promptTable = prefs.Prompt?.LocTable ?? hooked?.PromptTable;
        string? promptKey = prefs.Prompt?.LocEntryKey ?? hooked?.PromptKey;
        if (promptKey == null && screen is NDeckUpgradeSelectScreen)
        {
            promptTable = "card_selection";
            promptKey = "TO_UPGRADE";
        }

        int max = Math.Min(prefs.MaxSelect, cards.Count);
        int min = Math.Min(prefs.MinSelect, max);
        // Exact RunSession.CardSelectDecision parity: FromDeckForUpgrade requires picking >= 1 card (no cancel)
        bool isDeckUpgrade = methodTag == "FromDeckForUpgrade" && max > 0;
        if (isDeckUpgrade) min = Math.Max(min, 1);
        bool allowCancel = prefs.Cancelable && !isDeckUpgrade;
        bool upgradeAny = methodTag.Contains("ForUpgrade", StringComparison.Ordinal) || promptKey == "TO_UPGRADE";

        runStub.Selecting = new PendingCardChoice
        {
            Options = cards,
            Min = min,
            Max = max,
            Cancelable = allowCancel,
            Info = new CardSelectInfo
            {
                PromptTable = promptTable,
                PromptKey = promptKey,
                Source = hooked?.Source,
                Enchantment = enchant,
                Method = methodTag,
            },
        };
        runStub.SelectedIndices = selectedIdx;

        var d = new Decision(DecisionKind.CardSelect) { Selected = selectedSet.Count, Context = "牌组选牌" };
        bool canAddMore = selectedSet.Count < max;
        if (canAddMore)
        {
            foreach (var c in cards)
            {
                if (selectedSet.Contains(c)) continue;
                var card = c;
                // Exact Format-28 parity (RunSession.cs:568): pass Observation.UpgradedCopy(card) in B for UpgradePreview!
                d.Add(ActionKind.SelectCard, "选 " + CardTitle(card), () =>
                {
                    Invoke(screen, "OnCardClicked", card);
                    return Task.CompletedTask;
                }, a: card, b: upgradeAny ? Observation.UpgradedCopy(card) : null);
            }
        }
        if (selectedSet.Count >= min && (selectedSet.Count > 0 || min == 0))
        {
            var confirmBtn = Field<NConfirmButton>(screen, "_confirmButton");
            if (confirmBtn != null && confirmBtn.IsEnabled)
            {
                d.Add(ActionKind.ConfirmSelection, "确认选择", () =>
                {
                    confirmBtn.ForceClick();
                    return Task.CompletedTask;
                });
            }
        }
        if (allowCancel && selectedSet.Count == 0)
        {
            var closeBtn = Field<NBackButton>(screen, "_closeButton");
            if (closeBtn != null && closeBtn.IsEnabled)
            {
                d.Add(ActionKind.Leave, "取消", () =>
                {
                    closeBtn.ForceClick();
                    return Task.CompletedTask;
                });
            }
        }
        if (d.Choices.Count == 0) return null;
        string modeLabel = upgradeAny ? "选牌升级" : (promptKey == "TO_REMOVE" ? "选牌删除" : "选牌");
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · {modeLabel} ({selectedSet.Count}/{max})");
    }

    // ------------------------------------------------------------ Overlay: Choose A Relic

    BuiltDecision? BuildChooseRelic(NChooseARelicSelection screen, RunState state)
    {
        if (FieldVal<bool>(screen, "_screenComplete") || FieldVal<bool>(screen, "_relicSelected")) return null;
        var relics = Field<IReadOnlyList<RelicModel>>(screen, "_relics");
        var row = Field<Control>(screen, "_relicRow");
        if (relics == null || row == null) return null;

        var holders = WalkDescendants(row).OfType<NRelicBasicHolder>().ToList();
        var d = new Decision(DecisionKind.Treasure) { Context = "选择遗物" };
        for (int i = 0; i < relics.Count; i++)
        {
            var rel = relics[i];
            var holder = holders.FirstOrDefault(h => ReferenceEquals(Field<RelicModel>(h, "_model"), rel))
                ?? (i < holders.Count ? holders[i] : null);
            if (holder == null) continue;
            var hCap = holder;
            d.Add(ActionKind.PickRelic, "拿 " + ModelTitle(rel), () =>
            {
                Invoke(screen, "SelectHolder", hCap);
                return Task.CompletedTask;
            }, a: rel);
        }
        var skipBtn = Field<NClickableControl>(screen, "_skipButton");
        if (skipBtn != null && skipBtn.Visible && skipBtn.IsEnabled)
        {
            d.Add(ActionKind.SkipRelic, "跳过", () =>
            {
                Invoke(screen, "OnSkipButtonReleased", (object?)null);
                return Task.CompletedTask;
            });
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 选择遗物");
    }

    // ------------------------------------------------------------ Overlay: Rewards

    BuiltDecision? BuildRewards(NRewardsScreen screen, Player me, RunState state)
    {
        var set = Field<RewardsSet>(screen, "_rewardsSet");
        var buttons = Field<List<Control>>(screen, "_rewardButtons");
        var skippedBtns = Field<List<Control>>(screen, "_skippedRewardButtons");
        var proceed = Field<NProceedButton>(screen, "_proceedButton");
        bool isTerm = FieldVal<bool>(screen, "_isTerminal");
        bool skipDisallowed = FieldVal<bool>(screen, "_skipDisallowed");
        if (set == null || buttons == null) return null;

        if (!ReferenceEquals(_trackedRewardsSet, set))
        {
            _trackedRewardsSet = set;
            _skippedRewards.Clear();
            _lastOpenedOverlayReward = null;
            _sawRewardSubOverlay = false;
            _lastOpenedOverlayTicks = 0;
        }
        if (_lastOpenedOverlayReward != null)
        {
            if (_lastOpenedOverlayReward.SuccessfullySelected)
            {
                _lastOpenedOverlayReward = null;
                _sawRewardSubOverlay = false;
            }
            else if (_sawRewardSubOverlay)
            {
                // Sub-overlay actually opened and closed without claiming -> user/AI skipped it
                _skippedRewards.Add(_lastOpenedOverlayReward);
                _lastOpenedOverlayReward = null;
                _sawRewardSubOverlay = false;
            }
            else
            {
                double elapsedSec = (double)(Stopwatch.GetTimestamp() - _lastOpenedOverlayTicks) / Stopwatch.Frequency;
                if (elapsedSec < 1.2) return null; // Wait for card-reward sub-overlay to push onto NOverlayStack
                _lastOpenedOverlayReward = null;
            }
        }

        var skippedBtnSet = new HashSet<Control>(skippedBtns ?? Enumerable.Empty<Control>(), ReferenceEqualityComparer.Instance);
        var pairs = new List<(Reward Reward, NRewardButton Btn)>();
        foreach (var ctrl in buttons)
        {
            if (ctrl == null || !GodotObject.IsInstanceValid(ctrl) || !ctrl.Visible || skippedBtnSet.Contains(ctrl)) continue;
            if (ctrl is NRewardButton rb && rb.Reward is { SuccessfullySelected: false } r)
            {
                if (!_skippedRewards.Contains(r)) pairs.Add((r, rb));
            }
            else if (ctrl is NLinkedRewardSet lrs)
            {
                foreach (var sub in WalkDescendants(lrs).OfType<NRewardButton>())
                    if (sub.Visible && !skippedBtnSet.Contains(sub) && sub.Reward is { SuccessfullySelected: false } sr && !_skippedRewards.Contains(sr))
                        pairs.Add((sr, sub));
            }
        }

        var available = pairs
            .Where(p => !(p.Reward is PotionReward && !me.HasOpenPotionSlots))
            .ToList();

        // Exact Sts2Headless RewardsFlow parity (AutoGold & AutoRelics):
        // Models were trained with GoldReward and standalone no-downside RelicReward auto-claimed by engine.
        var autoGold = available.FirstOrDefault(p => p.Reward is GoldReward);
        if (autoGold.Reward is GoldReward gr)
        {
            var bCap = autoGold.Btn;
            var gd = new Decision(DecisionKind.Rewards) { Context = "自动领金币" };
            gd.Add(ActionKind.TakeReward, $"领 {gr.Amount} 金币", () =>
            {
                bCap.ForceClick();
                return Task.CompletedTask;
            }, a: gr);
            return new BuiltDecision(gd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 领金币", AutoImmediate: true);
        }

        var autoRelic = available.FirstOrDefault(p =>
            p.Reward is RelicReward rr && rr.ParentRewardSet == null && RewardsFlow.IsNoDownside(rr.Relic));
        if (autoRelic.Reward is RelicReward freeRel)
        {
            var bCap = autoRelic.Btn;
            var rd = new Decision(DecisionKind.Rewards) { Context = "自动领遗物" };
            rd.Add(ActionKind.TakeReward, "领遗物 " + ModelTitle(freeRel.Relic), () =>
            {
                bCap.ForceClick();
                return Task.CompletedTask;
            }, a: freeRel);
            return new BuiltDecision(rd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 领遗物", AutoImmediate: true);
        }

        RewardsFlow.Pending = new PendingRewards
        {
            Set = set,
            IsTerminal = isTerm,
            Available = available.Select(p => p.Reward).ToList(),
        };
        RewardsFlow.ActiveAttempted = _skippedRewards;

        var d = new Decision(DecisionKind.Rewards) { Context = isTerm ? "战斗奖励" : "额外奖励" };
        foreach (var (r, btn) in available)
        {
            var rCap = r;
            var bCap = btn;
            string label = r switch
            {
                GoldReward g => $"领 {g.Amount} 金币",
                PotionReward pr => "领药水 " + ModelTitle(pr.Potion),
                RelicReward rr => "领遗物 " + ModelTitle(rr.Relic),
                CardReward => "打开卡牌奖励",
                _ => "领 " + r.GetType().Name,
            };
            d.Add(ActionKind.TakeReward, label, () =>
            {
                if (rCap is CardReward or SpecialCardReward or CardRemovalReward or CardUpgradeReward)
                {
                    _lastOpenedOverlayReward = rCap;
                    _sawRewardSubOverlay = false;
                    _lastOpenedOverlayTicks = Stopwatch.GetTimestamp();
                }
                bCap.ForceClick();
                return Task.CompletedTask;
            }, a: r);
        }

        // Expose unclaimed card reward previews into Zone.RewardGroup1..3 (exact Format-28 parity)
        foreach (var (r, _) in available)
        {
            if (r is CardReward cr)
            {
                Zone z = Observation.RewardZone(set, cr);
                foreach (var card in cr.Cards) d.Shown.Add((card, z, 0));
            }
        }

        if ((!skipDisallowed || available.Count == 0) && proceed != null && proceed.IsEnabled)
        {
            d.Add(ActionKind.Leave, "离开奖励", () =>
            {
                proceed.ForceClick();
                return Task.CompletedTask;
            });
        }

        if (available.Count == 0 && d.Choices.Count == 1 && d.Choices[0].Kind == ActionKind.Leave)
            return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 离开奖励", AutoImmediate: true);

        AddOutOfCombatPotions(d, me);
        if (!me.HasOpenPotionSlots && pairs.Any(p => p.Reward is PotionReward))
        {
            AddPotionDiscards(d, me);
            foreach (var (r, _) in pairs)
                if (r is PotionReward { Potion: not null } pr) d.Shown.Add((pr, Zone.Offer, 0));
        }

        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 奖励页面");
    }

    // ------------------------------------------------------------ Overlay: Crystal Sphere

    BuiltDecision? BuildCrystalSphere(NCrystalSphereScreen screen, RunState state)
    {
        var entity = Field<CrystalSphereMinigame>(screen, "_entity");
        if (entity == null) return null;
        FakeScreens.CrystalSphere = entity;

        var proceed = Field<NProceedButton>(screen, "_proceedButton");
        if (entity.IsFinished)
        {
            if (proceed == null || !proceed.IsEnabled) return null;
            var ld = new Decision(DecisionKind.Minigame) { Context = "水晶球完成" };
            ld.Add(ActionKind.Leave, "离开水晶球", () => { proceed.ForceClick(); return Task.CompletedTask; });
            return new BuiltDecision(ld, "水晶球小游戏 · 完成", AutoImmediate: true);
        }

        var cellContainer = Field<Control>(screen, "_cellContainer");
        var bigBtn = Field<NClickableControl>(screen, "_bigDivinationButton");
        var smallBtn = Field<NClickableControl>(screen, "_smallDivinationButton");
        if (cellContainer == null) return null;

        var cellNodes = WalkDescendants(cellContainer).OfType<NCrystalSphereCell>().ToList();
        var d = new Decision(DecisionKind.Minigame) { Context = $"水晶球 余{entity.DivinationCount}次" };
        for (int tool = 0; tool <= 1; tool++)
        {
            bool big = tool == 1;
            for (int x = 0; x < entity.GridSize.X; x++)
            for (int y = 0; y < entity.GridSize.Y; y++)
            {
                var cell = entity.cells[x, y];
                if (!cell.IsHidden) continue;
                var node = cellNodes.FirstOrDefault(n => ReferenceEquals(n.Entity, cell));
                if (node == null) continue;
                var nCap = node;
                bool bCap = big;
                d.Add(ActionKind.MinigameCell, $"{(big ? "大占卜" : "小占卜")} ({x},{y})", () =>
                {
                    if (bCap && bigBtn != null) Invoke(screen, "SetBigDivination", bigBtn);
                    else if (!bCap && smallBtn != null) Invoke(screen, "SetSmallDivination", smallBtn);
                    nCap.ForceClick();
                    return Task.CompletedTask;
                }, f0: x, f1: y, f2: tool);
            }
        }
        if (d.Choices.Count == 0) return null;
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 水晶球");
    }

    // ------------------------------------------------------------ Map

    BuiltDecision? BuildMap(NMapScreen mapScreen, Player me, RunState state)
    {
        var next = RunSessionMap.Travelable(state).OrderBy(p => p.coord.col).ToList();
        if (next.Count == 0) return null;
        var dict = Field<Dictionary<MapCoord, NMapPoint>>(mapScreen, "_mapPointDictionary");

        var d = new Decision(DecisionKind.Map) { Context = $"第 {state.CurrentActIndex + 1} 幕 地图" };
        foreach (var p in next)
        {
            var dest = p;
            NMapPoint? mpNode = null;
            dict?.TryGetValue(dest.coord, out mpNode);
            string kindCn = dest.PointType switch
            {
                MapPointType.Monster => "普通战",
                MapPointType.Elite => "精英战",
                MapPointType.Boss => "Boss",
                MapPointType.Shop => "商店",
                MapPointType.RestSite => "篝火",
                MapPointType.Treasure => "宝箱",
                MapPointType.Unknown => "问号",
                _ => dest.PointType.ToString(),
            };
            d.Add(ActionKind.MapMove, $"前往 ({dest.coord.col},{dest.coord.row}) {kindCn}", () =>
            {
                if (mpNode != null && GodotObject.IsInstanceValid(mpNode))
                    mapScreen.OnMapPointSelectedLocally(mpNode);
                else
                {
                    var vote = new MapVote { coord = dest.coord, mapGenerationCount = RunManager.Instance.MapSelectionSynchronizer.MapGenerationCount };
                    RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new VoteForMapCoordAction(me, state.MapLocation, vote));
                }
                return Task.CompletedTask;
            }, a: dest);
        }
        AddOutOfCombatPotions(d, me);
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 地图选路");
    }

    // ------------------------------------------------------------ Event

    BuiltDecision? BuildEvent(NEventRoom room, Player me, RunState state)
    {
        // Handle Ancient dialogue pages ("继续") before options appear
        if (room.Layout is MegaCrit.Sts2.Core.Nodes.Events.NAncientEventLayout ancient
            && !PropVal<bool>(ancient, "IsDialogueOnLastLine", true))
        {
            var dlg = new Decision(DecisionKind.Event) { Context = "古神对话" };
            dlg.Add(ActionKind.EventOption, "继续对话", () =>
            {
                var hb = Field<NClickableControl>(ancient, "_dialogueHitbox");
                if (hb != null && hb.IsEnabled) hb.ForceClick();
                else Invoke(ancient, "OnDialogueHitboxClicked", (object?)null);
                return Task.CompletedTask;
            });
            return new BuiltDecision(dlg, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 古神对话", AutoImmediate: true);
        }

        // Handle embedded combat proceed button inside an event room
        if (room.EmbeddedCombatRoom is { } emb && GodotObject.IsInstanceValid(emb)
            && !CombatManager.Instance.IsInProgress && emb.ProceedButton is { IsEnabled: true } embProc && embProc.IsVisibleInTree())
        {
            var pd = new Decision(DecisionKind.Event) { Context = "事件战斗结束" };
            pd.Add(ActionKind.Leave, "继续前进", () => { embProc.ForceClick(); return Task.CompletedTask; });
            return new BuiltDecision(pd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 事件继续", AutoImmediate: true);
        }

        // Handle FakeMerchant open/close/proceed inside an event room
        if (room.CustomEventNode is Node fmNode && fmNode.GetType().Name == "NFakeMerchant")
        {
            var fmInv = Field<NMerchantInventory>(fmNode, "_inventory")
                ?? WalkDescendants(fmNode).OfType<NMerchantInventory>().FirstOrDefault();
            if (fmInv != null && fmInv.IsOpen && fmInv.Inventory != null)
            {
                return BuildMerchantInventory(fmInv, fmInv.Inventory, me, state, onLeave: () =>
                {
                    _leftShopFloor = state.TotalFloor;
                    fmInv.Close();
                }, title: "假商人");
            }
            if (fmInv != null && _leftShopFloor != state.TotalFloor && FieldVal<int>(fmInv, "_closeCount") == 0)
            {
                if (_shopOpenRequestedFloor != state.TotalFloor)
                {
                    var od = new Decision(DecisionKind.Shop) { Context = "打开假商人" };
                    od.Add(ActionKind.Leave, "打开假商人货架", () =>
                    {
                        _shopOpenRequestedFloor = state.TotalFloor;
                        Invoke(fmNode, "OpenInventory");
                        return Task.CompletedTask;
                    });
                    return new BuiltDecision(od, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 打开假商人", AutoImmediate: true);
                }
                return null;
            }
            var fmProc = Field<NProceedButton>(fmNode, "_proceedButton");
            if (fmProc != null && fmProc.IsEnabled && fmProc.IsVisibleInTree())
            {
                var pd = new Decision(DecisionKind.Shop) { Context = "离开假商人" };
                pd.Add(ActionKind.Leave, "离开假商人", () => { fmProc.ForceClick(); return Task.CompletedTask; });
                return new BuiltDecision(pd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 假商人继续", AutoImmediate: true);
            }
        }

        var ev = Field<EventModel>(room, "_event") ?? RunManager.Instance.EventSynchronizer.GetLocalEvent();
        if (ev == null) return null;
        var optButtons = room.Layout?.OptionButtons?.ToList() ?? new List<MegaCrit.Sts2.Core.Nodes.Events.NEventOptionButton>();

        // Finished events (Neow, Ancients, normal events after SetEventFinished, TheArchitect) show a "继续" (IsProceed) button
        if (ev.IsFinished)
        {
            var procBtn = optButtons.FirstOrDefault(b =>
                b != null && GodotObject.IsInstanceValid(b) && b.IsEnabled && b.IsVisibleInTree()
                && b.Option is { IsProceed: true, WasChosen: false });
            if (procBtn != null)
            {
                var bCap = procBtn;
                var pd = new Decision(DecisionKind.Event) { Context = "事件继续" };
                pd.Add(ActionKind.EventOption, "继续", () =>
                {
                    bCap.ForceClick();
                    return Task.CompletedTask;
                }, a: procBtn.Option);
                return new BuiltDecision(pd, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 事件继续", AutoImmediate: true);
            }
            return null;
        }

        var opts = ev.CurrentOptions;
        if (opts == null || opts.Count == 0) return null;

        var d = new Decision(DecisionKind.Event) { Context = ev.Id.Entry };
        for (int i = 0; i < opts.Count; i++)
        {
            var opt = opts[i];
            if (opt.IsLocked || opt.WasChosen || ExcludedEventOptions.Contains(opt.TextKey)) continue;
            int idx = i;
            var btn = optButtons.FirstOrDefault(b => ReferenceEquals(b.Option, opt) || PropVal<int>(b, "Index", -1) == idx);
            // If UI buttons exist for this layout, wait while they are disabled/animating in
            if (btn != null && (!GodotObject.IsInstanceValid(btn) || !btn.IsEnabled || !btn.IsVisibleInTree()))
                continue;
            string label = "";
            try { label = StripRich(opt.Title.GetFormattedText()); } catch { }
            if (string.IsNullOrWhiteSpace(label)) label = opt.IsProceed ? "继续" : opt.TextKey;
            var tip = HoverObject(opt);
            var bCap = btn;
            d.Add(ActionKind.EventOption, label, () =>
            {
                if (bCap != null && GodotObject.IsInstanceValid(bCap) && bCap.IsEnabled)
                    bCap.ForceClick();
                else if (opt.IsProceed)
                    TaskHelper.RunSafely(opt.Chosen());
                else
                    room.OptionButtonClicked(opt, idx);
                return Task.CompletedTask;
            }, a: opt, b: tip);
        }
        if (d.Choices.Count == 0) return null;
        if (d.Choices.Count == 1 && d.Choices[0].A is EventOption { IsProceed: true })
            return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 事件继续", AutoImmediate: true);
        AddOutOfCombatPotions(d, me);
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 事件 {ModelTitle(ev)}");
    }

    static AbstractModel? HoverObject(EventOption opt)
    {
        if (opt.HoverTips == null) return null;
        foreach (var tip in opt.HoverTips)
        {
            var m = tip is MegaCrit.Sts2.Core.HoverTips.HoverTip ht ? ht.CanonicalModel
                  : tip is MegaCrit.Sts2.Core.HoverTips.CardHoverTip ct ? ct.Card
                  : null;
            if (m is CardModel or PotionModel || (m is RelicModel r && r.Id != opt.Relic?.Id)) return m;
        }
        return null;
    }

    // ------------------------------------------------------------ Rest Site

    BuiltDecision? BuildRestSite(NRestSiteRoom room, Player me, RunState state)
    {
        var sync = RunManager.Instance.RestSiteSynchronizer;
        var opts = sync.GetLocalOptions();
        var d = new Decision(DecisionKind.RestSite) { Context = "休息处" };
        bool canSmith = opts.Any(o => o is SmithRestSiteOption && o.IsEnabled);
        for (int i = 0; i < opts.Count; i++)
        {
            var opt = opts[i];
            if (!opt.IsEnabled) continue;
            if (opt is HealRestSiteOption && canSmith && RunSession.RestHealInfo(me) is { actual: 0, extra: 0 }) continue;
            int idx = i;
            string label = opt switch
            {
                HealRestSiteOption => $"休息 (+{RunSession.RestHealInfo(me).actual} HP)",
                SmithRestSiteOption => "锻造升级",
                _ => opt.OptionId,
            };
            d.Add(ActionKind.RestOption, label, () =>
            {
                var btn = room.GetButtonForOption(opt);
                if (btn != null && btn.IsEnabled) btn.ForceClick();
                else sync.ChooseLocalOption(idx);
                return Task.CompletedTask;
            }, a: opt);
        }
        if (room.ProceedButton != null && room.ProceedButton.IsEnabled)
        {
            d.Add(ActionKind.Leave, "离开篝火", () =>
            {
                room.ProceedButton.ForceClick();
                return Task.CompletedTask;
            });
        }
        if (d.Choices.Count == 0) return null;
        if (d.Choices.Count == 1 && d.Choices[0].Kind == ActionKind.Leave)
            return new BuiltDecision(d, "休息处 · 离开", AutoImmediate: true);
        AddOutOfCombatPotions(d, me);
        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 休息处");
    }

    // ------------------------------------------------------------ Shop

    BuiltDecision? BuildShop(NMerchantRoom room, Player me, RunState state)
    {
        var invNode = room.Inventory;
        if (invNode != null && invNode.IsOpen && invNode.Inventory != null)
        {
            return BuildMerchantInventory(invNode, invNode.Inventory, me, state, onLeave: () =>
            {
                _leftShopFloor = state.TotalFloor;
                invNode.Close();
            }, title: $"商店 ({me.Gold}G)");
        }

        // Before entering inventory once on this floor, open it and wait for the rug animation (never click Proceed prematurely!)
        int closeCount = invNode != null ? FieldVal<int>(invNode, "_closeCount") : 0;
        if (_leftShopFloor != state.TotalFloor && closeCount == 0)
        {
            if (_shopOpenRequestedFloor != state.TotalFloor)
            {
                var od = new Decision(DecisionKind.Shop) { Context = "进入商店" };
                od.Add(ActionKind.Leave, "打开商店货架", () =>
                {
                    _shopOpenRequestedFloor = state.TotalFloor;
                    room.OpenInventory();
                    return Task.CompletedTask;
                });
                return new BuiltDecision(od, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 打开商店", AutoImmediate: true);
            }
            return null;
        }

        if (room.ProceedButton != null && room.ProceedButton.IsEnabled && room.ProceedButton.IsVisibleInTree())
        {
            var pd = new Decision(DecisionKind.Shop) { Context = "离开商店" };
            pd.Add(ActionKind.Leave, "离开商店", () =>
            {
                room.ProceedButton.ForceClick();
                return Task.CompletedTask;
            });
            return new BuiltDecision(pd, "商店 · 继续", AutoImmediate: true);
        }
        return null;
    }

    BuiltDecision? BuildMerchantInventory(NMerchantInventory invNode, MerchantInventory inv, Player me, RunState state, Action onLeave, string title)
    {
        if (FieldVal<bool>(invNode, "_isInputBlocked")) return null;
        var d = new Decision(DecisionKind.Shop) { Context = $"金币 {me.Gold}" };
        var slotMap = new Dictionary<MerchantEntry, NMerchantSlot>(ReferenceEqualityComparer.Instance);
        foreach (var slot in invNode.GetAllSlots())
            if (slot.Entry != null) slotMap[slot.Entry] = slot;

        foreach (MerchantEntry e in inv.AllEntries)
        {
            if (e.IsStocked && !e.EnoughGold && e is not MerchantCardRemovalEntry { Used: true })
                d.Locked.Add((EntryObject(e), e.Cost));
            if (!e.IsStocked || !e.EnoughGold) continue;
            if (e is MerchantPotionEntry && !me.HasOpenPotionSlots) continue;
            if (e is MerchantCardRemovalEntry { Used: true }) continue;

            slotMap.TryGetValue(e, out var slotNode);
            var entry = e;
            d.Add(ActionKind.Buy, $"买 {EntryLabel(entry)} ({entry.Cost}G)", () =>
            {
                if (slotNode != null && GodotObject.IsInstanceValid(slotNode))
                {
                    // OnSelected() is private on base class NMerchantSlot and runs the full UI purchase flow
                    var onSel = typeof(NMerchantSlot).GetMethod("OnSelected", Priv);
                    if (onSel?.Invoke(slotNode, null) is Task st)
                    {
                        TaskHelper.RunSafely(st);
                        return Task.CompletedTask;
                    }
                }
                TaskHelper.RunSafely(entry.OnTryPurchaseUnsynchronized(inv));
                return Task.CompletedTask;
            }, a: EntryObject(entry), f0: entry.Cost);
        }

        d.Add(ActionKind.Leave, "离开商店", () =>
        {
            onLeave();
            return Task.CompletedTask;
        });

        AddOutOfCombatPotions(d, me);
        if (!me.HasOpenPotionSlots && inv.AllEntries.Any(e => e is MerchantPotionEntry && e.IsStocked && e.EnoughGold))
            AddPotionDiscards(d, me);
        if (!me.HasOpenPotionSlots)
            foreach (var e in inv.AllEntries)
                if (e is MerchantPotionEntry { Model: { } p } && e.IsStocked) d.Shown.Add((p, Zone.Offer, e.Cost));

        return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · {title}");
    }

    static string EntryLabel(MerchantEntry e) => e switch
    {
        MerchantCardEntry { CreationResult.Card: { } mc } => CardTitle(mc),
        MerchantRelicEntry r => ModelTitle(r.Model, "遗物"),
        MerchantPotionEntry p => ModelTitle(p.Model, "药水"),
        MerchantCardRemovalEntry => "删牌",
        _ => e.GetType().Name,
    };

    static object EntryObject(MerchantEntry e) => e switch
    {
        MerchantCardEntry { CreationResult.Card: { } mc } => mc,
        MerchantRelicEntry { Model: { } r } => r,
        MerchantPotionEntry { Model: { } p } => p,
        _ => e,
    };

    // ------------------------------------------------------------ Treasure

    BuiltDecision? BuildTreasure(NTreasureRoom room, Player me, RunState state)
    {
        bool colOpen = FieldVal<bool>(room, "_isRelicCollectionOpen");
        var col = Field<NTreasureRoomRelicCollection>(room, "_relicCollection");
        if (colOpen && col != null && col.HoldersInUse.Count > 0)
        {
            // Exact Sts2Headless AutoRelics parity: single standalone no-downside treasure relic is auto-taken
            if (col.HoldersInUse.Count == 1 && col.HoldersInUse[0].Relic?.Model is { } singleRel && RewardsFlow.IsNoDownside(singleRel))
            {
                var hCap = col.HoldersInUse[0];
                var td = new Decision(DecisionKind.Treasure) { Context = "自动拿宝箱遗物" };
                td.Add(ActionKind.PickRelic, "拿 " + ModelTitle(singleRel), () =>
                {
                    hCap.ForceClick();
                    return Task.CompletedTask;
                }, a: singleRel);
                return new BuiltDecision(td, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 宝箱遗物", AutoImmediate: true);
            }
            var d = new Decision(DecisionKind.Treasure) { Context = "宝箱遗物" };
            foreach (var holder in col.HoldersInUse)
            {
                var rel = holder.Relic?.Model;
                if (rel == null) continue;
                var hCap = holder;
                d.Add(ActionKind.PickRelic, "拿 " + ModelTitle(rel), () =>
                {
                    hCap.ForceClick();
                    return Task.CompletedTask;
                }, a: rel);
            }
            d.Add(ActionKind.SkipRelic, "跳过", () =>
            {
                RunManager.Instance.TreasureRoomRelicSynchronizer.SkipRelicLocally();
                return Task.CompletedTask;
            });
            AddOutOfCombatPotions(d, me);
            return new BuiltDecision(d, $"第 {state.CurrentActIndex + 1} 幕 {state.TotalFloor} 层 · 宝箱选遗物");
        }

        var chestBtn = Field<NClickableControl>(room, "_chestButton");
        if (chestBtn != null && chestBtn.Visible && chestBtn.IsEnabled)
        {
            var cd = new Decision(DecisionKind.Treasure) { Context = "打开宝箱" };
            cd.Add(ActionKind.Leave, "打开宝箱", () => { chestBtn.ForceClick(); return Task.CompletedTask; });
            return new BuiltDecision(cd, "宝箱房 · 开箱", AutoImmediate: true);
        }

        if (room.ProceedButton != null && room.ProceedButton.IsEnabled)
        {
            var pd = new Decision(DecisionKind.Treasure) { Context = "离开宝箱" };
            pd.Add(ActionKind.Leave, "离开宝箱", () => { room.ProceedButton.ForceClick(); return Task.CompletedTask; });
            return new BuiltDecision(pd, "宝箱房 · 继续", AutoImmediate: true);
        }
        return null;
    }
}

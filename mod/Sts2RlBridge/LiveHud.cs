using Godot;

namespace Sts2RlBridge;

/// <summary>
/// Pure-C# Godot HUD manager using composition over built-in GodotSharp nodes
/// (does NOT subclass Node/CanvasLayer so it works cleanly without Godot.NET.Sdk source generators).
/// </summary>
public sealed class LiveHud
{
    public CanvasLayer Root { get; }
    readonly Label _headerLabel;
    readonly Label _statusLabel;
    readonly Label _contextLabel;
    readonly Label[] _rowLabels = new Label[3];
    readonly ProgressBar[] _rowBars = new ProgressBar[3];
    readonly Label _hotkeyLabel;

    public bool Visible
    {
        get => GodotObject.IsInstanceValid(Root) && Root.Visible;
        set { if (GodotObject.IsInstanceValid(Root)) Root.Visible = value; }
    }

    public LiveHud()
    {
        Root = new CanvasLayer
        {
            Layer = 120,
            Name = "Sts2RlBridgeHud",
        };

        var full = new Control
        {
            Name = "Sts2RlBridgeFullRoot",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        full.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        Root.AddChild(full);

        var panel = new PanelContainer
        {
            Name = "Sts2RlBridgePanel",
            AnchorLeft = 1f,
            AnchorRight = 1f,
            AnchorTop = 0f,
            AnchorBottom = 0f,
            OffsetLeft = -420f,
            OffsetRight = -16f,
            OffsetTop = 122f,
            OffsetBottom = 122f,
            GrowHorizontal = Control.GrowDirection.Begin,
            GrowVertical = Control.GrowDirection.End,
            CustomMinimumSize = new Vector2(404f, 0f),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        var style = new StyleBoxFlat
        {
            BgColor = new Color(0.06f, 0.08f, 0.13f, 0.88f),
            BorderColor = new Color(0.32f, 0.72f, 0.96f, 0.88f),
            BorderWidthLeft = 2,
            BorderWidthTop = 2,
            BorderWidthRight = 2,
            BorderWidthBottom = 2,
            CornerRadiusTopLeft = 8,
            CornerRadiusTopRight = 8,
            CornerRadiusBottomLeft = 8,
            CornerRadiusBottomRight = 8,
            ContentMarginLeft = 12,
            ContentMarginRight = 12,
            ContentMarginTop = 10,
            ContentMarginBottom = 10,
        };
        panel.AddThemeStyleboxOverride("panel", style);
        full.AddChild(panel);

        var vbox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        vbox.AddThemeConstantOverride("separation", 5);
        panel.AddChild(vbox);

        _headerLabel = MakeLabel("STS2-RL · Unified-128x4  [仅建议]", 16, new Color(0.55f, 0.90f, 1.0f));
        _statusLabel = MakeLabel("○ 等待本地 Python 推理服务 (127.0.0.1:18528)", 13, new Color(0.96f, 0.76f, 0.32f));
        _contextLabel = MakeLabel("已挂载，等待可决策局面...", 13, new Color(0.84f, 0.88f, 0.94f));
        vbox.AddChild(_headerLabel);
        vbox.AddChild(_statusLabel);
        vbox.AddChild(_contextLabel);

        for (int i = 0; i < 3; i++)
        {
            var rowBox = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            rowBox.AddThemeConstantOverride("separation", 2);
            _rowLabels[i] = MakeLabel("", 14, i == 0 ? new Color(1.0f, 0.95f, 0.62f) : new Color(0.86f, 0.90f, 0.95f));
            _rowBars[i] = new ProgressBar
            {
                MinValue = 0,
                MaxValue = 100,
                Value = 0,
                ShowPercentage = false,
                CustomMinimumSize = new Vector2(0, 7),
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            var bgBar = new StyleBoxFlat
            {
                BgColor = new Color(0.16f, 0.20f, 0.28f, 0.92f),
                CornerRadiusTopLeft = 3,
                CornerRadiusTopRight = 3,
                CornerRadiusBottomLeft = 3,
                CornerRadiusBottomRight = 3,
            };
            var fgBar = new StyleBoxFlat
            {
                BgColor = i == 0 ? new Color(0.28f, 0.84f, 0.56f, 0.96f) : new Color(0.35f, 0.62f, 0.90f, 0.88f),
                CornerRadiusTopLeft = 3,
                CornerRadiusTopRight = 3,
                CornerRadiusBottomLeft = 3,
                CornerRadiusBottomRight = 3,
            };
            _rowBars[i].AddThemeStyleboxOverride("background", bgBar);
            _rowBars[i].AddThemeStyleboxOverride("fill", fgBar);
            rowBox.AddChild(_rowLabels[i]);
            rowBox.AddChild(_rowBars[i]);
            vbox.AddChild(rowBox);
        }

        _hotkeyLabel = MakeLabel("[F8] 自动:关  [F9] 单步  [F6] 间隔:0.35s  [F7] 显隐", 12, new Color(0.64f, 0.70f, 0.80f));
        vbox.AddChild(_hotkeyLabel);
    }

    static Label MakeLabel(string text, int fontSize, Color color)
    {
        var l = new Label
        {
            Text = text,
            AutowrapMode = TextServer.AutowrapMode.Off,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        l.AddThemeFontSizeOverride("font_size", fontSize);
        l.AddThemeColorOverride("font_color", color);
        return l;
    }

    public void UpdateView(
        bool connected,
        bool autoPlay,
        double paceSec,
        string statusNote,
        string contextText,
        AdviceResponse? advice)
    {
        if (!GodotObject.IsInstanceValid(Root)) return;
        string modelName = advice?.Model ?? "Unified-128x4";
        string modeTag = autoPlay ? "自动代打" : "仅建议";
        _headerLabel.Text = $"STS2-RL · {modelName}  [{modeTag}]";

        if (connected)
        {
            string guardTag = string.IsNullOrEmpty(advice?.Guard) ? "" : $" | 护栏:{advice!.Guard}";
            string msTag = advice != null ? $" ({advice.LatencyMs:F1}ms)" : "";
            _statusLabel.Text = $"● 已连接{msTag}{guardTag}" + (string.IsNullOrEmpty(statusNote) ? "" : $" · {statusNote}");
            _statusLabel.AddThemeColorOverride("font_color", autoPlay ? new Color(0.35f, 0.92f, 0.58f) : new Color(0.45f, 0.86f, 0.98f));
        }
        else
        {
            _statusLabel.Text = $"○ {statusNote}";
            _statusLabel.AddThemeColorOverride("font_color", new Color(0.96f, 0.72f, 0.30f));
        }

        _contextLabel.Text = string.IsNullOrEmpty(contextText) ? "等待可决策局面..." : contextText;

        for (int i = 0; i < 3; i++)
        {
            if (advice != null && i < advice.Top.Count)
            {
                var c = advice.Top[i];
                string star = c.Index == advice.Action ? "▶ " : "  ";
                _rowLabels[i].Text = $"{star}{i + 1}. {c.Label}  ({c.Prob * 100f:F1}%)";
                _rowBars[i].Value = Math.Clamp(c.Prob * 100f, 0f, 100f);
                _rowLabels[i].Visible = true;
                _rowBars[i].Visible = true;
            }
            else
            {
                _rowLabels[i].Visible = false;
                _rowBars[i].Visible = false;
            }
        }

        _hotkeyLabel.Text = $"[F8] 自动:{(autoPlay ? "开" : "关")}  [F9] 单步  [F6] 间隔:{paceSec:F2}s  [F7] 显隐";
    }
}

using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>Live-game adapter implementing the exact minimal surface read by verbatim Observation.cs / Obs/*.cs.</summary>
public sealed class CardSelectInfo
{
    public string? PromptTable { get; init; }
    public string? PromptKey { get; init; }
    public AbstractModel? Source { get; init; }
    public EnchantmentModel? Enchantment { get; init; }
    public string Method { get; init; } = "";
}

public sealed class PendingCardChoice
{
    public IReadOnlyList<CardModel> Options { get; init; } = Array.Empty<CardModel>();
    public int Min { get; init; }
    public int Max { get; init; }
    public bool Cancelable { get; init; }
    public CardSelectInfo? Info { get; init; }
}

public sealed class PendingRewards
{
    public RewardsSet Set { get; init; } = null!;
    public bool IsTerminal { get; init; }
    public IReadOnlyList<Reward> Available { get; init; } = Array.Empty<Reward>();
}

public sealed class RunSession
{
    public static RunState State => RunManager.Instance.DebugOnlyGetState()!;

    public bool IsVictory { get; set; }
    public int Steps { get; set; }
    public bool CombatOnly => false;
    public PendingCardChoice? Selecting { get; set; }
    public IReadOnlyList<int> SelectedIndices { get; set; } = Array.Empty<int>();

    /// <summary>No-op in live bridge (never reseeds real game RNG).</summary>
    internal static void Reseed(uint seed, bool keepTop = false) { }

    /// <summary>Exact rest-site heal preview helper matching Sts2Headless RunSession.RestHealInfo.</summary>
    internal static (int actual, int nominal, int extra) RestHealInfo(Player p)
    {
        var cr = p.Creature;
        int nominal = (int)HealRestSiteOption.GetHealAmount(p);
        int actual = Math.Clamp(nominal, 0, Math.Max(0, cr.MaxHp - cr.CurrentHp));
        int extra = 0;
        foreach (var m in p.RunState.IterateHookListeners(null))
        {
            int n = m.ModifyExtraRestSiteHealText(p, Array.Empty<MegaCrit.Sts2.Core.Localization.LocString>()).Count;
            if (n > 0 && m.ModifyRestSiteHealAmount(cr, 100m) == 100m) extra += n;
        }
        return (actual, nominal, extra);
    }
}

public static class RunSessionMap
{
    public static IEnumerable<MapPoint> Travelable(RunState s)
    {
        var map = s.Map;
        if (s.VisitedMapCoords.Count == 0) return new[] { map.StartingMapPoint };
        MapCoord last = s.VisitedMapCoords[^1];
        if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord) return new[] { map.SecondBossMapPoint };
        if (last.row == map.GetRowCount() - 1) return new[] { map.BossMapPoint };
        var point = map.GetPoint(last);
        return point == null ? new[] { map.StartingMapPoint } : MapTravel.GetTravelablePointsFrom(s, point);
    }
}

public static class RewardsFlow
{
    public static PendingRewards? Pending { get; set; }
    public static RewardsSet? ActiveSet { get; set; }
    public static HashSet<Reward>? ActiveAttempted { get; set; }
    public static Reward? ActiveChoice { get; set; }
    public static HashSet<string> NoDownside { get; } = new(StringComparer.Ordinal);

    public static void LoadNoDownside(string path)
    {
        NoDownside.Clear();
        if (!File.Exists(path)) return;
        foreach (string raw in File.ReadAllLines(path))
        {
            string line = raw.Trim();
            if (line.Length > 0 && !line.StartsWith('#')) NoDownside.Add(line);
        }
    }

    public static bool IsNoDownside(RelicModel? r) => r != null && NoDownside.Contains(r.Id.Entry);

    public static IEnumerable<Reward> Unclaimed(RewardsSet set, HashSet<Reward>? attempted, Reward? exclude) =>
        set.Rewards.Where(r => !r.SuccessfullySelected && r != exclude && (attempted == null || !attempted.Contains(r)));
}

public static class UiFlows
{
    public static int CombatsWon { get; set; }
}

public static class FakeScreens
{
    public static CrystalSphereMinigame? CrystalSphere { get; set; }
}

public static class AgentCardSelector
{
    public static PotionModel? UsingPotion { get; set; }
}

public static class Snapshot
{
    public static string? Extra(object? _) => null;
}

public static class Catalog
{
    static readonly MethodInfo? GenMoves = GameCompat.Method(
        typeof(MonsterModel),
        "GenerateMoveStateMachine",
        BindingFlags.NonPublic | BindingFlags.Instance,
        "Live bridge monster move lookup");

    internal static IEnumerable<string> MoveKeys(MonsterModel m)
    {
        if (GenMoves == null) return Enumerable.Empty<string>();
        MonsterMoveStateMachine? sm = null;
        try { sm = (MonsterMoveStateMachine)GenMoves.Invoke(m, null)!; }
        catch
        {
            try { sm = (MonsterMoveStateMachine)GenMoves.Invoke(m.ToMutable(), null)!; }
            catch { }
        }
        return sm == null
            ? Enumerable.Empty<string>()
            : sm.States.Where(kv => kv.Value is MoveState).Select(kv => Vocab.Move(m, kv.Key));
    }
}

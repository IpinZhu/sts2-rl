import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts import study_entity_ar16_context as context
from sts2_rl.entity_student import PublicPosition, collate_public


class ContextProbeTests(unittest.TestCase):
    def test_probe_retains_original_offsets_and_rebuilds_dense_prefix(self):
        seeds = [f"AR15E{i:06X}" for i in range(12)]
        joined = {s:{"G2":dict(seed=s, outcome="lost", act=0, floor=17, decisions=100)} for s in seeds}
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            directory = root/"exact-G2"
            directory.mkdir()
            for offset, matched in ((0, True), (8, False)):
                block = seeds[offset:offset+4]
                doc = dict(batch=dict(runs=[joined[s]["G2"] for s in block]),
                           records={block[0]:dict(archived=joined[block[0]]["G2"],reproduced=matched)})
                (directory/f"{offset:06d}.json").write_text(json.dumps(doc),encoding="utf-8")
            plan = context.select_probe(root,seeds,joined)
        self.assertEqual(plan["seed"], seeds[8])
        self.assertEqual(plan["sparse_offsets"], [0,8])
        self.assertEqual(plan["dense_offsets"], [0,4,8])

    def test_compares_only_model_consumed_header_columns(self):
        obs=SimpleNamespace(act=0,floor=3,hp=70,in_combat=True,num_actions=2,
                            header=np.array([28,2,0]),tok_ints=np.zeros((1,5)),tok_feats=np.zeros((1,30)),
                            cand_ints=np.zeros((2,5)),cand_feats=np.zeros((2,20)))
        original=context.frame_record(obs,0,(1,))
        obs.header[2]=99
        header_diff=context.frame_record(obs,0,(1,))
        same=context.compare_trace([original],[header_diff])
        self.assertEqual(same["status"],"identical")
        self.assertEqual(same["earlier_raw_header_only"],1)
        choice=context.frame_record(obs,1,(1,))
        self.assertEqual(context.compare_trace([original],[choice])["status"],"action_changed_on_same_input")
        obs.tok_feats[0,0]=1
        input_diff=context.frame_record(obs,1,(1,))
        delta=context.compare_trace([original],[input_diff])
        self.assertEqual(delta["status"],"input_changed")
        self.assertEqual(delta["changed_policy_fields"],["tok_feats"])

    def test_combat_counter_uses_each_lanes_public_reset_value(self):
        counts = {0: 30, 1: 7}
        originals = {}

        def engine_call(engine, commands):
            for lane in commands:
                header = np.zeros(34, dtype=np.int32)
                header[[0, 10, 12]] = [28, 99, counts[lane]]
                header.flags.writeable = False
                originals[lane] = SimpleNamespace(
                    act=0, floor=2, hp=80, in_combat=True, done=False, stuck=False, num_actions=1,
                    header=header, combats_won=counts[lane], tok_ints=np.zeros((1, 5)),
                    tok_feats=np.zeros((1, 30)), cand_ints=np.zeros((1, 5)), cand_feats=np.zeros((1, 20)),
                )
            return {lane: (originals[lane], None) for lane in commands}

        call, starts, traces, last = context.counter_calls(engine_call, (10, 12), lambda obs: None, fresh=False)
        starts_reply = call(None, {0: dict(op="reset", seed="A"), 1: dict(op="reset", seed="B")})
        self.assertEqual([starts_reply[lane][0].combats_won for lane in (0, 1)], [0, 0])
        counts[0] = 32
        a = call(None, {0: dict(op="step", action=0)})[0][0]
        self.assertEqual(a.header[[10, 12]].tolist(), [99, 2])
        self.assertEqual(a.combats_won, 2)
        self.assertEqual(originals[0].header[12], 32)
        self.assertIs(a.tok_feats, originals[0].tok_feats)
        c = call(None, {0: dict(op="reset", seed="C")})[0][0]
        self.assertEqual(c.combats_won, 0)
        self.assertEqual(starts, {"A": 30, "B": 7, "C": 32})
        self.assertEqual(last["A"], 32)
        self.assertEqual(len(traces["A"]), 1)

        fresh, *_ = context.counter_calls(engine_call, (12,), lambda obs: None, fresh=True)
        with self.assertRaisesRegex(ValueError, "Fresh engine start count"):
            fresh(None, {0: dict(op="reset", seed="A")})

    def test_token_feature_delta_can_explain_byte_only_mismatch(self):
        ids = np.array([[15, 1, 0, -1, 0]], dtype=np.int32)
        left = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
        right = np.array([[-0.0, 1.0, 2.25]], dtype=np.float32)
        result = context.token_feature_delta((ids,left), (ids,right), ["<pad>","STAT.A"], {15:"COMBAT_STAT"}.get)
        self.assertEqual(result["changed_cells"], 2)
        a, b = result["cells"]
        self.assertEqual((a["feature"],a["kind"],a["key"]), (0,"COMBAT_STAT","STAT.A"))
        self.assertNotEqual(a["before_bytes"], a["after_bytes"])
        self.assertEqual((b["feature"],b["before"],b["after"]), (2,2.0,2.25))
        changed_ids = ids.copy()
        changed_ids[0,1] = 2
        layout = context.token_feature_delta((ids,left), (changed_ids,right), [], {}.get)
        self.assertEqual(layout["status"], "different_token_layout")

    def test_trial_patch_keeps_format28_slot_and_format29_compaction(self):
        original = ('                    if (V29 && em is MegaCrit.Sts2.Core.Models.Events.Trial && dv.Name == "EntrantNumber") continue;\n'
                    '                    _f[j < 4 ? 8 + j : 12 + j] = (float)dv.BaseValue; j++;\n')
        patched = context.trial_option_patch(original)
        self.assertIn('dv.Name == "EntrantNumber"', patched)
        self.assertIn('if (V29 && trialEntrant) continue;', patched)
        self.assertIn('_f[j < 4 ? 8 + j : 12 + j] = trialEntrant ? 0f : (float)dv.BaseValue; j++;', patched)
        with self.assertRaisesRegex(ValueError, 'absent or ambiguous'):
            context.trial_option_patch(original * 2)

    def test_trial_reference_pair_requires_exact_actions_and_other_features(self):
        old = dict(action=0, candidate=[12,44], policy_fields=dict(tok_feats="old", cand_feats="same"))
        changed = dict(old, policy_fields=dict(tok_feats="updated", cand_feats="same"))
        pair = context.trial_reference_pair([old,old], [changed,changed], {0})
        self.assertTrue(pair["same_action_stream"])
        self.assertEqual(pair["first_unexpected"], [dict(step=1,fields=["tok_feats"])])
        other = dict(changed, action=1, policy_fields=dict(tok_feats="updated", cand_feats="changed"))
        pair = context.trial_reference_pair([old], [other], {0})
        self.assertFalse(pair["same_action_stream"])
        self.assertEqual(pair["unexpected_frames"], 1)

    def test_same_frame_diagnostic_respects_executed_reference_and_cand_key(self):
        class Policy(torch.nn.Module):
            def __init__(self, values):
                super().__init__()
                self.register_buffer("logits",torch.tensor(values))

            def forward(self, *batch):
                return self.logits[None,:]

        positions=PublicPosition(torch.zeros(34,dtype=torch.long),torch.zeros((1,5),dtype=torch.long),
                                 torch.zeros((1,30)),torch.tensor([[5,0,-1,1,0],[7,0,-1,2,0]]),torch.zeros((2,20)))
        models={"G2":Policy([2.,0.]),"F3":Policy([0.,2.]),"N3":Policy([3.,0.])}
        trace=[dict(action=1,floor=1,hp=70,combat=True),dict(action=0,floor=2,hp=60,combat=True)]
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            vocab=Path(folder)/"vocab.txt"
            vocab.write_text("PAD\nCARD.A\nCARD.B\n",encoding="utf-8")
            report=context.same_frame_choices(models,[(0,positions),(1,positions)],trace,vocab,collate_public)
        self.assertEqual(report["g2_cpu_agrees_with_executed"],1)
        split=report["first_act1_disagreement_on_g2_public_frames"]
        self.assertEqual(set(split),{"F3"})
        self.assertEqual(split["F3"]["step"],1)
        self.assertEqual(split["F3"]["choices"]["F3"]["vocab_key"],"CARD.B")


    def test_trace_prints_changed_columns_and_scores_header_only_frames(self):
        class Policy(torch.nn.Module):
            def forward(self, header, *args):
                x=header[:,1].float()-1.5
                return torch.stack((x,-x),dim=-1)

        obs=SimpleNamespace(act=0,floor=1,hp=80,in_combat=False,num_actions=2,
                            header=np.zeros(34,dtype=np.int32),tok_ints=np.array([[1,1,0,0,0],[2,2,0,0,0]]),
                            tok_feats=np.zeros((2,30)),cand_ints=np.array([[2,0,1,0,0],[2,1,-1,0,0]]),
                            cand_feats=np.zeros((2,20)))
        def position():
            return PublicPosition(*(torch.tensor(getattr(obs,k)) for k in
                                    ("header","tok_ints","tok_feats","cand_ints","cand_feats")))

        obs.header[[1,16]]=[1,1]
        sparse=context.frame_record(obs,1,(1,16),retain_header=True)
        sparse_pos=position()
        obs.header[[1,16]]=[2,2]
        dense=context.frame_record(obs,0,(1,16),retain_header=True)
        dense_pos=position()
        vocab=["<pad>","CARD.CARD_A","MONSTER.MONSTER_B"]
        report=context.input_differences([sparse],[dense],(1,16),(16,),vocab,
                                         ({0:sparse_pos},{0:dense_pos}),Policy().eval(),collate_public)
        self.assertEqual(report["first_policy_header_change"]["columns"],
                         [dict(column=1,sparse=1,dense=2),dict(column=16,sparse=1,dense=2,
                                                            sparse_vocab="CARD.CARD_A",dense_vocab="MONSTER.MONSTER_B")])
        self.assertEqual(report["first_header_only_cpu_greedy_change"]["dense_cpu"],0)
        self.assertEqual(report["header_only_frames_scored"],1)
        refs=context.decode_candidate(dense_pos,0,vocab)["entity_references"]
        self.assertEqual(refs["a"]["vocab_key"],"CARD.CARD_A")
        self.assertEqual(refs["b"]["vocab_key"],"MONSTER.MONSTER_B")
        self.assertIsNone(context.decode_candidate(dense_pos,1,vocab)["entity_references"]["b"])


if __name__ == "__main__":
    unittest.main()

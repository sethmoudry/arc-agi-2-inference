import asyncio
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor'))
import correctness_sglang as c


class CorrectnessUnitTests(unittest.TestCase):
    def _host_cli(self, churn, shared=True, stage='host'):
        argv = [
            '--stage', stage, '--endpoint', 'http://127.0.0.1:8003',
            '--prepared', 'prepared.json', '--noise-result', 'noise.json',
            '--histories', 'histories.json',
            '--out', 'result', '--churn', str(churn),
        ]
        if shared:
            argv.append('--shared-host-churn')
        return c.parse_args(argv)

    def test_parallel_score_checks_flag_is_opt_in_and_requires_shared_host_stage(self):
        self.assertFalse(self._host_cli(3).parallel_score_checks)
        common = ['--stage', 'host', '--endpoint', 'http://127.0.0.1:8003',
                  '--prepared', 'prepared.json', '--noise-result', 'noise.json',
                  '--out', 'result', '--parallel-score-checks']
        self.assertTrue(c.parse_args(common + ['--shared-host-churn']).parallel_score_checks)
        with self.assertRaises(SystemExit):
            c.parse_args(common)
        with self.assertRaises(SystemExit):
            c.parse_args(common + ['--shared-host-churn', '--stage', 'all',
                                   '--histories', 'histories.json'])

    def test_shared_host_churn_accepts_thirty_two_histories(self):
        args = self._host_cli(32)
        self.assertEqual(args.churn, 32)
        self.assertTrue(args.shared_host_churn)

    def test_shared_all_stage_accepts_thirty_two_histories(self):
        args = self._host_cli(32, stage='all')
        self.assertEqual(args.churn, 32)

    def test_shared_host_churn_rejects_more_than_thirty_two_histories(self):
        with self.assertRaises(SystemExit):
            self._host_cli(33)

    def test_flags_off_churn_cap_remains_twenty_four(self):
        with self.assertRaises(SystemExit):
            self._host_cli(32, shared=False)

    def test_shared_churn_does_not_raise_cap_for_compare_stage(self):
        with self.assertRaises(SystemExit):
            self._host_cli(32, stage='compare')

    def test_score_alignment_and_finite_values(self):
        prefix = [10, 11]
        target = [12, 13]
        response = {
            'prompt_token_ids': prefix + target,
            'output_ids': [20],
            'meta_info': {
                'input_token_logprobs': [[None, 11], [-0.2, 12], [-0.4, 13]],
                'input_top_logprobs': [[], [[-0.1, 12]], [[-0.2, 13]]],
            },
        }
        parsed = c.parse_score(response, prefix, target)
        self.assertAlmostEqual(parsed['mean_nll'], 0.3)
        self.assertEqual(parsed['target_logprobs'], [-0.2, -0.4])
        self.assertEqual(parsed['top1_first_target'], 12)

        response['meta_info']['input_token_logprobs'][1][0] = math.nan
        with self.assertRaisesRegex(ValueError, 'not finite'):
            c.parse_score(response, prefix, target)

    def test_host_gate_uses_twice_noise_floor(self):
        comparison = {'host_tier_tokens': 8, 'mean_nll_delta': 0.019,
                      'first_generated_token_agrees': True}
        gate = c.host_gate(comparison, 0.01, 'valid output')
        self.assertEqual(gate['status'], 'PASS')
        self.assertAlmostEqual(gate['threshold_nll_delta'], 0.02)
        comparison['mean_nll_delta'] = 0.021
        self.assertEqual(c.host_gate(comparison, 0.01, 'valid output')['status'], 'FAIL')

    def test_free_generated_token_gate_does_not_gate_forced_token_argmax(self):
        comparison={'host_tier_tokens':8,'mean_nll_delta':0.001,
                    'first_generated_token_agrees':True,
                    'forced_first_target_top1_agrees':False}
        gate=c.host_gate(comparison,0.01,'Readable generated text.')
        self.assertEqual(gate['status'],'PASS')

    def test_shared_noise_floor_accepts_delta_above_local_zero(self):
        local_case_delta = 0.0
        shared_floor = max(local_case_delta, 0.01)
        comparison = {'host_tier_tokens': 8, 'mean_nll_delta': 0.015,
                      'first_generated_token_agrees': True}
        gate = c.host_gate(comparison, shared_floor, 'valid output')
        self.assertEqual(gate['status'], 'PASS')
        self.assertEqual(gate['gate_noise_floor'], 0.01)
        self.assertEqual(gate['threshold_nll_delta'], 0.02)

    def test_compare_uses_both_flag_off_scores_and_reports_token_deltas(self):
        current = {'target_logprobs': [-0.2, -0.5], 'mean_nll': 0.35}
        saved = {'alone': {'target_logprobs': [-0.1, -0.5], 'mean_nll': 0.30},
                 'mixed': {'target_logprobs': [-0.2, -0.4], 'mean_nll': 0.30}}
        result = c.compare_scores(current, saved)
        self.assertAlmostEqual(result['saved_score_deltas']['alone'], 0.05)
        self.assertAlmostEqual(result['saved_score_deltas']['mixed'], 0.05)
        self.assertAlmostEqual(result['per_token_logprob_deltas']['alone']['mean_abs_logprob_delta'], 0.05)
        self.assertAlmostEqual(result['per_token_logprob_deltas']['mixed']['max_abs_logprob_delta'], 0.1)
        gate = c.compare_gate({**result, 'first_generated_token_agrees': True, 'generated_text': 'A clear reply.'}, 0.03)
        self.assertEqual(gate['status'], 'PASS')
        self.assertAlmostEqual(gate['threshold_nll_delta'], 0.06)
        self.assertTrue(gate['text_review_required'])

    def test_compare_fails_if_either_reference_exceeds_shared_floor(self):
        comparison = {'saved_score_deltas': {'alone': 0.01, 'mixed': 0.021},
                      'first_generated_token_agrees': True, 'generated_text': 'Reply'}
        gate = c.compare_gate(comparison, 0.01)
        self.assertEqual(gate['status'], 'FAIL')
        self.assertFalse(gate['score_gate'])

    def test_unproven_host_hit_stays_incomplete(self):
        for hit in (None, 0):
            gate = c.host_gate({'host_tier_tokens': hit, 'mean_nll_delta': 1.0,
                                'first_generated_token_agrees': False}, 0.001, '')
            self.assertEqual(gate['status'], 'INCOMPLETE')
            self.assertFalse(gate['host_hit_proven'])
            self.assertIsNone(gate['score_gate'])

    def test_host_reload_requires_host_tier_counter_and_scores_fixed_tokens(self):
        async def scenario():
            host_score_calls = 0
            reset_calls = 0
            async def reset():
                nonlocal reset_calls
                reset_calls += 1
                return {'running':0,'waiting':0,'flush_http_status':200}
            async def post(path, body):
                nonlocal host_score_calls
                meta = {'cached_tokens': 0}
                if body.get('return_logprob'):
                    meta.update(input_token_logprobs=[[None, 2], [-0.2, 3], [-0.4, 4]],
                                input_top_logprobs=[[], [[-0.1, 3]], [[-0.2, 4]]])
                    if body.get('cache_salt') is None:
                        host_score_calls += 1
                        meta['cached_tokens_details'] = {'device': 0, 'host': 8}
                    prompt_ids = [1, 2, 3, 4]
                else:
                    prompt_ids = body['input_ids']
                output = [9] if body.get('cache_salt') is None else [10]
                return {'prompt_token_ids': prompt_ids, 'output_ids': output, 'text': 'ok', 'meta_info': meta}

            async def get(path):
                return 'sglang:kv_evictable_tokens{tp_rank="0"} 12\n'

            item = {'id': 'real-history', 'ids': [1, 2], 'media': [], 'target': [3, 4]}
            with tempfile.TemporaryDirectory() as temp:
                result = await c.host_reload(post, get, item, [dict(item), dict(item)], 0, 1, Path(temp), reset)
                self.assertEqual(result['host_tier_tokens'], 8)
                self.assertEqual(result['host_score']['target_logprobs'], [-0.2, -0.4])
                self.assertFalse(result['first_generated_token_agrees'])
                self.assertTrue(result['forced_first_target_top1_agrees'])
                self.assertFalse(result['post_continuation_output_ids_agree'])
                self.assertEqual(host_score_calls, 1)
                self.assertEqual(reset_calls,1)
                self.assertEqual(result['cache_reset']['flush_http_status'],200)
                self.assertEqual(result['churn_input_tokens'], 2)
                self.assertEqual(result['required_churn_tokens'], 1)
                self.assertEqual(result['overrun_tokens'], 1)
                self.assertEqual(len(result['attempts']), 1)
                self.assertEqual(result['attempts'][0]['churn_prefixes'], 1)
                self.assertTrue(result['attempts'][0]['metrics_after_score']['sglang:kv_evictable_tokens'])
        asyncio.run(scenario())

    def test_shared_host_churn_primes_all_cases_then_proves_each_host_and_cold_score(self):
        async def scenario(parallel):
            events = []
            active = 0
            peak = 0
            async def reset():
                events.append(('reset', None))
                return {'running': 0, 'waiting': 0, 'flush_http_status': 200}
            async def post(path, body):
                nonlocal active, peak
                ids = body['input_ids']
                if body.get('return_logprob'):
                    is_cold = body.get('cache_salt') is not None
                    events.append(('cold_score' if is_cold else 'host_score', ids[-1]))
                    active += 1
                    peak = max(peak, active)
                    await asyncio.sleep(0.002 * (4 - ids[0]))
                    active -= 1
                    events.append(('cold_done' if is_cold else 'host_done', ids[0]))
                    meta = {'cached_tokens': 0 if is_cold else 4,
                            'cached_tokens_details': {'device': 0, 'host': 0 if is_cold else 8},
                            'input_token_logprobs': [[None, ids[-3]], [-0.2, 3], [-0.4, 4]],
                            'input_top_logprobs': [[], [[-0.1, 3]], [[-0.2, 4]]]}
                    return {'prompt_token_ids': ids, 'output_ids': [9], 'text': 'ok', 'meta_info': meta}
                label = ('prime' if body.get('cache_salt') is None else 'churn')
                self.assertEqual(body['sampling_params']['max_new_tokens'], 1)
                events.append((label, ids[0]))
                return {'prompt_token_ids': ids, 'output_ids': [9], 'text': 'ok',
                        'meta_info': {'cached_tokens': 0}}
            async def get(path):
                return 'sglang:kv_evictable_tokens{tp_rank="0"} 12\n'
            items = [dict(id=f'case-{i}', ids=[i + 1, i + 2], media=[], target=[3, 4])
                     for i in range(3)]
            churn = [dict(id='churn-a', ids=[10, 11, 12], media=[]),
                     dict(id='churn-b', ids=[20, 21], media=[])]
            with tempfile.TemporaryDirectory() as temp:
                got = await c.shared_host_reload(post, get, items, churn, 5, Path(temp), reset,
                                                 parallel_score_checks=parallel)
                self.assertEqual(len(got), 3)
                self.assertEqual([row['host_response']['prompt_token_ids'][0] for row in got],
                                 [1, 2, 3])
                self.assertEqual(peak, 3 if parallel else 1)
                if parallel:
                    self.assertEqual([event[1] for event in events if event[0] == 'host_done'],
                                     [3, 2, 1])
                    self.assertLess(max(i for i, event in enumerate(events)
                                        if event[0] == 'host_done'),
                                    min(i for i, event in enumerate(events)
                                        if event[0] == 'cold_score'))
                self.assertTrue(all(row['host_tier_tokens'] == 8 for row in got))
                self.assertTrue(all(row['shared_host_churn'] for row in got))
                self.assertEqual([row['churn_input_tokens'] for row in got], [5, 5, 5])
                preload = json.loads((Path(temp) / 'shared_preloads.json').read_text())
                self.assertEqual(preload['schema'], 'sglang.shared_host_preloads.v1')
                self.assertEqual(len(preload['preloads']), 2)
                self.assertEqual(preload['preloads'][0]['prompt_ids_sha256'],
                                 c.prompt_ids_sha256(churn[0]['ids']))
                self.assertTrue(all((Path(temp) / f'case_{i}_host_attempt_0.json').exists()
                                    for i in range(3)))
            labels = [event[0] for event in events]
            self.assertEqual(labels[:4], ['reset', 'prime', 'prime', 'prime'])
            first_churn = labels.index('churn')
            first_score = labels.index('host_score')
            self.assertGreater(first_churn, 3)
            self.assertGreater(first_score, first_churn)
            self.assertEqual(labels.count('churn'), 2)
            self.assertEqual(labels.count('host_score'), 3)
            self.assertEqual(labels.count('cold_score'), 3)
        asyncio.run(scenario(False))
        asyncio.run(scenario(True))

    def test_churn_selection_fills_pool_with_minimum_overrun(self):
        items=[{'id':'a','ids':[1,2,3,4,5,6]}, {'id':'b','ids':[1,2,3,4]},
               {'id':'c','ids':[1,2,3]}, {'id':'d','ids':[1,2]}]
        selected=c.select_churn_histories(items,7)
        self.assertEqual([x['id'] for x in selected],['a','d'])
        self.assertEqual(sum(len(x['ids']) for x in selected),8)

    def test_host_evidence_attaches_only_to_scored_cases_and_keeps_churn_rows(self):
        prepared=[]
        for i in range(4):
            item={'id':f'case-{i}','ids':[i+1,i+2],'media':[],'target':[i+3]}
            item['case_sha256']=c.case_sha256(item)
            prepared.append(item)
        evidence=[{'id':item['id'],'case_sha256':item['case_sha256'],'alone':{},'mixed':{}}
                  for item in prepared[:3]]
        loaded=c.attach_noise_evidence(prepared,{'cases':evidence},3)
        self.assertEqual(len(loaded),4)
        self.assertEqual([x['id'] for x in loaded[3:]],['case-3'])
        self.assertTrue(all('noise' in x for x in loaded[:3]))
        self.assertNotIn('noise',loaded[3])

    def test_case_id_moves_selected_noise_case_first_and_keeps_churn(self):
        prepared=[{'id':f'case-{i}'} for i in range(4)]
        ordered=c.order_case_first(prepared,'case-2')
        self.assertEqual([x['id'] for x in ordered],['case-2','case-0','case-1','case-3'])
        self.assertEqual(c.order_case_first(prepared,None),prepared)
        with self.assertRaisesRegex(ValueError,'not found'):
            c.order_case_first(prepared,'missing')

    def test_pool_size_and_metrics_parse_from_real_endpoint_shapes(self):
        info = {'internal_states': [{'max_total_num_tokens': 650000}, {'max_total_num_tokens': 650000}]}
        self.assertEqual(c.pool_tokens_from_server_info(info), 650000)
        metrics = c.parse_metrics_snapshot('# help\nsglang:kv_used_tokens{tp_rank="0"} 23\nother_metric 2\n')
        self.assertEqual(metrics['sglang:kv_used_tokens'][0]['value'], 23)
        self.assertEqual(metrics['sglang:kv_available_tokens'], [])

    def test_pool_capacity_uses_scheduler_virtual_metrics_for_baseline_and_dcp(self):
        labels='engine_type="unified",model_name="flashnext",tp_rank="0"'
        baseline=(f'sglang:kv_available_tokens{{{labels}}} 100000\n'
                  f'sglang:kv_evictable_tokens{{{labels}}} 200000\n'
                  f'sglang:kv_used_tokens{{{labels}}} 51680\n')
        got=c.resolve_pool_capacity({'dcp_size':1,'max_total_num_tokens':351680},baseline)
        self.assertEqual(got['tokens'],351680)
        self.assertEqual(got['source'],'scheduler_metrics_virtual_capacity')
        dcp=(f'sglang:kv_available_tokens{{{labels}}} 421376\n'
             f'sglang:kv_evictable_tokens{{{labels}}} 96960\n'
             f'sglang:kv_used_tokens{{{labels}}} 71872\n')
        got=c.resolve_pool_capacity({'dcp_size':2,'max_total_num_tokens':295104},dcp)
        self.assertEqual(got['tokens'],590208)
        self.assertEqual(got['server_info_tokens'],295104)
        self.assertEqual(got['source'],'scheduler_metrics_virtual_capacity')

    def test_pool_capacity_selects_unified_tp0_and_rejects_mixed_series(self):
        labels='engine_type="unified",model_name="flashnext",tp_rank="0"'
        distractors=('sglang:kv_available_tokens{engine_type="unified",model_name="draft",tp_rank="1"} 900\n'
                     'sglang:kv_evictable_tokens{engine_type="legacy",model_name="flashnext",tp_rank="0"} 800\n'
                     'sglang:kv_used_tokens{engine_type="unified",model_name="flashnext",tp_rank="1"} 700\n')
        metrics=(f'sglang:kv_available_tokens{{{labels}}} 100\n'
                 f'sglang:kv_evictable_tokens{{{labels}}} 200\n'
                 f'sglang:kv_used_tokens{{{labels}}} 50\n'+distractors)
        got=c.resolve_pool_capacity({'dcp_size':2,'max_total_num_tokens':175},metrics)
        self.assertEqual(got['tokens'],350)
        mismatched=(f'sglang:kv_available_tokens{{{labels}}} 100\n'
                    'sglang:kv_evictable_tokens{engine_type="unified",model_name="other",tp_rank="0"} 200\n'
                    f'sglang:kv_used_tokens{{{labels}}} 50\n')
        with self.assertRaisesRegex(ValueError,'different labels'):
            c.resolve_pool_capacity({'dcp_size':2,'max_total_num_tokens':175},mismatched)

    def test_pool_capacity_server_info_fallback_is_non_dcp_only(self):
        got=c.resolve_pool_capacity({'dcp_size':1,'max_total_num_tokens':351680},'')
        self.assertEqual(got['tokens'],351680)
        self.assertEqual(got['source'],'server_info_non_dcp_fallback')
        with self.assertRaisesRegex(ValueError,'fallback requires DCP=1'):
            c.resolve_pool_capacity({'dcp_size':2,'max_total_num_tokens':295104},'')

    def test_noise_floor_runs_concurrent_long_load_and_keeps_raw_responses(self):
        async def scenario():
            active = 0
            maximum = 0
            bodies = []

            async def post(path, body):
                nonlocal active, maximum
                active += 1
                maximum = max(maximum, active)
                bodies.append(body)
                await asyncio.sleep(0.01)
                active -= 1
                ids = body['input_ids']
                score = body.get('return_logprob')
                meta = {'cached_tokens': 0}
                if score:
                    prefix = [1, 2]
                    target = [3, 4]
                    meta.update(input_token_logprobs=[[None, 2], [-0.2, 3], [-0.4, 4]],
                                input_top_logprobs=[[], [[-0.1, 3]], [[-0.2, 4]]])
                    ids = prefix + target
                return {'prompt_token_ids': ids, 'output_ids': [7], 'text': 'ok', 'meta_info': meta}

            item = {'ids': [1, 2], 'media': [], 'target': [3, 4]}
            evidence = await c.noise_floor(post, item, [dict(item, target=[]), dict(item, target=[])])
            self.assertGreaterEqual(maximum, 2)
            self.assertTrue(all(b['sampling_params']['max_new_tokens'] == 64
                                for b in bodies if not b.get('return_logprob')))
            self.assertTrue(all(b['sampling_params']['max_new_tokens'] == 128
                                for b in bodies if b.get('return_logprob')))
            self.assertIn('output_ids', evidence['alone_response'])
            self.assertIn('output_ids', evidence['mixed_response'])
            self.assertEqual(evidence['mean_nll_delta'], 0)
        asyncio.run(scenario())


if __name__ == '__main__':
    unittest.main()

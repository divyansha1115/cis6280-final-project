"""Assignment entry points: module imports, self-contained index limits, and sampler reseeding."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from assignment.training import _cli

try:
    import torch
except ImportError:
    torch = None

PROBE = '''
def work(x):
    return x + 1


def main():
    import pickle
    return pickle.loads(pickle.dumps(work))(1)
'''


class ScriptLoading(unittest.TestCase):
    def test_script_functions_pickle_for_worker_processes(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root)/'scripts').mkdir()
            (Path(root)/'scripts'/'assignment_probe.py').write_text(PROBE)
            with mock.patch.object(_cli, 'ROOT', Path(root)):
                self.assertEqual(_cli.run('assignment_probe.py'), 2)

    def test_stage_entrypoints_exist_and_import(self):
        stages = [
            'assignment.training.data.collect',
            'assignment.training.data.cache',
            'assignment.training.data.encode',
            'assignment.training.data.collect_onpolicy',
            'assignment.training.training.train_jepa',
            'assignment.training.training.train_policy',
            'assignment.training.training.finetune_onpolicy',
            'assignment.training.planning.evaluate',
            'assignment.training.planning.goals',
        ]
        for name in stages:
            mod = importlib.import_module(name)
            self.assertTrue(callable(getattr(mod, 'main', None)), name)


@unittest.skipIf(torch is None, 'torch is not installed')
class AgentAndPolicyModules(unittest.TestCase):
    def test_modules_import(self):
        for name in ['assignment.training.training.jepa', 'assignment.training.training.policy',
                     'assignment.training.planning.agent', 'cube_pick.stack_latent_policy',
                     'cube_pick.stack_jepa']:
            importlib.import_module(name)

    def test_episode_limits_work_without_raw_manifest(self):
        from assignment.training.training.policy import episode_limits
        index_with_steps = {
            'roots': ['/nonexistent/training/machine/path'],
            'episodes': [
                {'episode_id': 'ep0', 'length': 50, 'control_steps': 200},
                {'episode_id': 'ep1', 'length': 30, 'control_steps': 200},
            ],
        }
        np.testing.assert_array_equal(episode_limits(index_with_steps), np.array([40, 29]))
        index_fallback = {
            'roots': ['/nonexistent/training/machine/path'],
            'episodes': [{'episode_id': 'ep0', 'length': 50}],
        }
        with self.assertWarns(UserWarning):
            np.testing.assert_array_equal(episode_limits(index_fallback), np.array([49]))

    def test_reset_seed_makes_samples_independent_of_history(self):
        from assignment.training.planning.agent import GoalPlanningAgent, LatentPolicyAgent
        for cls in (LatentPolicyAgent, GoalPlanningAgent):
            agent = cls.__new__(cls)
            agent.generator = torch.Generator().manual_seed(0)
            draws = []
            for burn in (0, 5):
                torch.randn(burn, generator=agent.generator)
                LatentPolicyAgent.reset(agent, seed=100038)
                draws.append(torch.randn(4, generator=agent.generator))
            self.assertTrue(torch.equal(*draws))

    def _goal_agent(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        agent = GoalPlanningAgent.__new__(GoalPlanningAgent)
        agent.generator = torch.Generator().manual_seed(0)
        agent.goals = None
        agent._encode = lambda frames: torch.as_tensor(frames, dtype=torch.float32).flatten(1)
        return agent

    def test_goal_reset_reseeds_and_sets_switch_gaps(self):
        agent = self._goal_agent()
        goals, init = np.array([[[1.]], [[3.]]]), np.array([[0.]])
        draws = []
        for burn in (0, 5):
            torch.randn(burn, generator=agent.generator)
            agent.reset(goals, init, seed=100038)
            draws.append(torch.randn(4, generator=agent.generator))
        self.assertTrue(torch.equal(*draws))
        self.assertEqual(agent.gap.tolist(), [1., 4.])

    def test_goal_reset_validates_before_changing_state(self):
        agent = self._goal_agent()
        agent.reset(np.array([[[1.]], [[3.]]]), np.array([[0.]]))
        with self.assertRaises(ValueError):
            agent.reset(np.zeros((3, 1, 1)))
        self.assertEqual(len(agent.goals), 2)
        self.assertEqual(len(agent.gap), 2)
        agent.reset()
        with self.assertRaises(RuntimeError):
            agent.step(np.zeros((1, 1)))

    def _advance_agent(self, tau=.25, timeout=None, patience=None, patience_tau=None, lookahead=0):
        """Subgoals at 0, 10, 20, 30 after an initial frame at -10: every gap is 100."""
        agent = self._goal_agent()
        agent.tau, agent.timeout, agent.patience, agent.patience_tau, agent.lookahead = \
            tau, timeout, patience, patience_tau, lookahead
        agent.reset(np.array([[[0.]], [[10.]], [[20.]], [[30.]]]), np.array([[-10.]]))
        return agent

    def _walk(self, agent, positions):
        out = []
        for x in positions:
            out.append((agent.goal_index(torch.tensor([float(x)])), agent.last_reason))
        return out

    def test_default_advance_rule_is_the_threshold_rule(self):
        agent = self._advance_agent()
        # 6 away from g0: 36 >= 0.25 * 100, so it never advances however long it waits.
        self.assertEqual({i for i, _ in self._walk(agent, [6.]*500)}, {0})
        # 4 away: 16 < 25 advances to g1, which is 6 away (36), so it stops there.
        self.assertEqual(self._walk(agent, [4.]), [(1, 'threshold')])
        # One frame can pass several subgoals: with tau=1 (threshold 100), 5 is 25 from g0 and
        # from g1, but 225 from g2.
        agent = self._advance_agent(tau=1.)
        self.assertEqual(self._walk(agent, [5.]), [(2, 'threshold')])

    def test_timeout_advances_after_the_given_control_steps(self):
        agent = self._advance_agent(timeout=50)   # 10 decisions of STRIDE=5 steps
        walk = self._walk(agent, [-50.]*25)        # far from every subgoal: only the timeout fires
        self.assertEqual([i for i, _ in walk[:9]], [0]*9)
        self.assertEqual(walk[9], (1, 'timeout'))
        self.assertEqual(walk[19], (2, 'timeout'))   # the dwell counter restarts on the new subgoal
        self.assertEqual(sum(r == 'timeout' for _, r in walk), 2)

    def test_patience_needs_a_plateau_close_enough_to_the_subgoal(self):
        agent = self._advance_agent(patience=25, patience_tau=.5)   # 5 decisions; 0.5 * 100 = 50
        walk = self._walk(agent, [9., 8., 7., 6., 6., 6., 6., 6., 6.])
        self.assertEqual([i for i, _ in walk[:8]], [0]*8)   # best 36 at the 4th frame, no gain after
        self.assertEqual(walk[8], (1, 'patience'))
        far = self._advance_agent(patience=25, patience_tau=.5)
        self.assertEqual({i for i, _ in self._walk(far, [8.]*100)}, {0})   # best 64 is not below 50

    def test_lookahead_jumps_to_a_closer_later_subgoal(self):
        agent = self._advance_agent(lookahead=2)
        self.assertEqual(self._walk(agent, [19.]), [(2, 'lookahead')])
        self.assertEqual(self._walk(agent, [29.]), [(3, 'lookahead')])
        self.assertEqual(self._walk(self._advance_agent(), [19.]), [(0, 'none')])

    def test_extra_rules_never_pass_the_last_subgoal(self):
        agent = self._advance_agent(timeout=5, patience=5, patience_tau=10., lookahead=3)
        self.assertEqual({i for i, _ in self._walk(agent, [100.]*20)[3:]}, {3})

    def test_advance_rule_arguments_are_validated_before_loading(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        for kwargs in (dict(patience=10), dict(patience_tau=.5), dict(timeout=0), dict(lookahead=-1),
                       dict(lookahead=1.5)):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                GoalPlanningAgent('/nonexistent/policy.pt', 'cpu', **kwargs)

    def test_finetune_reload_picks_up_shards_that_become_readable(self):
        from assignment.training.training.finetune_onpolicy import KEYS, Train
        shard = {k: np.zeros((1, 1, 1), np.float16) for k in KEYS}
        with tempfile.TemporaryDirectory() as root:
            np.savez(Path(root)/'train-r000-00000.npz', **shard)
            Path(root, 'train-r001-00000.npz').write_bytes(b'partial')
            train = Train(root, 'cpu')
            self.assertEqual(train.n, 1)
            np.savez(Path(root)/'train-r001-00000.npz', **shard)
            self.assertTrue(train.reload())
            self.assertEqual(train.n, 2)
            self.assertFalse(train.reload())


if __name__ == '__main__':
    unittest.main()

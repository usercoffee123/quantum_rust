"""Check protocol and lifecycle against real subprocess pipes."""

from pathlib import Path
import sys
from textwrap import dedent
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rust_jsonl import RustRequestError, RustSession, RustWorkerError


def session(source):
    return RustSession(sys.executable, '-c', dedent(source))


class RustJsonlTests(unittest.TestCase):
    def test_requests_reuse_worker_and_recover_after_rejection(self):
        with session('''
            import json, sys
            failed = False
            for i, line in enumerate(sys.stdin):
                if json.loads(line).get('reject'):
                    failed = True
                    print(json.dumps({'error': 'invalid request'}), flush=True)
                else:
                    print(json.dumps({'index': i}), flush=True)
            sys.exit(int(failed))
        ''') as worker:
            actual, elapsed = worker.run({})
            self.assertEqual(actual, {'index': 0})
            self.assertGreater(elapsed, 0)
            with self.assertRaisesRegex(RustRequestError, 'invalid request'):
                worker.run({'reject': True})
            self.assertEqual(worker.run({})[0], {'index': 2})
        worker.close()
        with self.assertRaisesRegex(RustWorkerError, 'closed'):
            worker.run({})

    def test_stderr_does_not_block_a_response_and_is_retained_on_exit(self):
        with self.assertRaises(RustWorkerError) as error:
            with session('''
                import sys
                sys.stderr.write('x' * (1 << 20) + '\\ndiagnostic\\n')
                sys.stdin.readline()
                print('{}', flush=True)
                sys.stdin.read()
                sys.exit(7)
            ''') as worker:
                self.assertEqual(worker.run({})[0], {})
        self.assertTrue(str(error.exception).startswith('Rust worker failed (exit 7)'))
        self.assertTrue(str(error.exception).endswith('diagnostic'))
        self.assertLess(len(str(error.exception)), 4200)

    def test_unexpected_exit_one_is_not_a_request_error(self):
        with session('''
            import sys
            sys.stdin.readline()
            print('unexpected failure', file=sys.stderr)
            sys.exit(1)
        ''') as worker:
            with self.assertRaisesRegex(RustWorkerError, r'exit 1\): unexpected failure'):
                worker.run({})

    def test_invalid_response_closes_worker(self):
        with session('''
            import sys
            sys.stdin.readline()
            print('[]', flush=True)
            sys.stdin.read()
        ''') as worker:
            with self.assertRaisesRegex(RustWorkerError, 'expected a JSON object'):
                worker.run({})
            with self.assertRaisesRegex(RustWorkerError, 'closed'):
                worker.run({})

    def test_nonfinite_json_is_rejected_before_writing(self):
        with session('''
            import sys
            for i, line in enumerate(sys.stdin):
                print('{"index": %d}' % i, flush=True)
        ''') as worker:
            with self.assertRaisesRegex(ValueError, 'not JSON compliant'):
                worker.run({'invalid': float('nan')})
            self.assertEqual(worker.run({})[0], {'index': 0})


if __name__ == '__main__':
    unittest.main()

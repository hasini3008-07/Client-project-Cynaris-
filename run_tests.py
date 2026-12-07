"""Run all unit tests and report results."""
import sys, os, unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

loader = unittest.TestLoader()
suite  = loader.discover(start_dir=os.path.join(ROOT, "tests"), pattern="test_*.py")

runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
result = runner.run(suite)

print("\n" + "="*55)
print(f"Total tests : {result.testsRun}")
print(f"Failures    : {len(result.failures)}")
print(f"Errors      : {len(result.errors)}")
print(f"Skipped     : {len(result.skipped)}")
status = "PASS" if result.wasSuccessful() else "FAIL"
print(f"Result      : {status}")
print("="*55)

sys.exit(0 if result.wasSuccessful() else 1)

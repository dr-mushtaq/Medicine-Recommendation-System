#!/usr/bin/env python
"""
Comprehensive test runner script with reporting.
Validates the entire system works correctly.
"""
import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime

class TestRunner:
    """Run all tests and generate report."""

    def __init__(self):
        self.backend_path = Path(__file__).parent.parent
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "tests": {},
            "summary": {}
        }

    def run_command(self, cmd, description):
        """Run a command and capture output."""
        print(f"\n{'='*70}")
        print(f"Running: {description}")
        print(f"Command: {' '.join(cmd)}")
        print('='*70)

        try:
            result = subprocess.run(
                cmd,
                cwd=self.backend_path,
                capture_output=True,
                text=True,
                timeout=300
            )

            print(result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)

            return result.returncode == 0, result.stdout
        except subprocess.TimeoutExpired:
            print(f"✗ Test timed out: {description}")
            return False, ""
        except Exception as e:
            print(f"✗ Error running test: {e}")
            return False, ""

    def run_unit_tests(self):
        """Run unit tests."""
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/test_api.py::TestNLPPipeline",
            "-v", "--tb=short"
        ]
        success, output = self.run_command(cmd, "NLP Pipeline Tests")
        self.results["tests"]["nlp"] = {"passed": success, "output": output[:500]}
        return success

    def run_model_tests(self):
        """Run model tests."""
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/test_api.py::TestModelService",
            "-v", "--tb=short"
        ]
        success, output = self.run_command(cmd, "Model Service Tests")
        self.results["tests"]["model"] = {"passed": success, "output": output[:500]}
        return success

    def run_api_tests(self):
        """Run API endpoint tests."""
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/test_api.py::TestPredictEndpoint",
            "tests/test_api.py::TestChatEndpoint",
            "tests/test_api.py::TestHealthEndpoint",
            "-v", "--tb=short"
        ]
        success, output = self.run_command(cmd, "API Endpoint Tests")
        self.results["tests"]["api"] = {"passed": success, "output": output[:500]}
        return success

    def run_integration_tests(self):
        """Run integration tests."""
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/test_api.py::TestIntegration",
            "-v", "--tb=short"
        ]
        success, output = self.run_command(cmd, "Integration Tests")
        self.results["tests"]["integration"] = {"passed": success, "output": output[:500]}
        return success

    def run_coverage(self):
        """Run tests with coverage."""
        cmd = [
            sys.executable, "-m", "pytest",
            "tests/", "-v",
            "--cov=app",
            "--cov-report=term-missing",
            "--tb=short"
        ]
        success, output = self.run_command(cmd, "Coverage Report")

        # Extract coverage percentage
        if "%" in output:
            lines = output.split('\n')
            for line in lines:
                if "TOTAL" in line:
                    self.results["coverage"] = line.strip()
                    break

        return success

    def generate_report(self):
        """Generate test report."""
        print(f"\n{'='*70}")
        print("TEST SUMMARY REPORT")
        print('='*70)

        all_passed = all(
            test.get("passed", False)
            for test in self.results["tests"].values()
        )

        print(f"\nTimestamp: {self.results['timestamp']}")
        print(f"\nTest Results:")
        for test_name, result in self.results["tests"].items():
            status = "✓ PASSED" if result["passed"] else "✗ FAILED"
            print(f"  {test_name:20} {status}")

        if "coverage" in self.results:
            print(f"\n{self.results['coverage']}")

        print(f"\n{'='*70}")
        if all_passed:
            print("✓ ALL TESTS PASSED - System is working correctly!")
        else:
            print("✗ SOME TESTS FAILED - Please review the output above")
        print('='*70)

        return all_passed

    def run_all(self):
        """Run all test suites."""
        print("\n" + "="*70)
        print("MEDICINE RECOMMENDATION SYSTEM - COMPREHENSIVE TEST SUITE")
        print("="*70)

        results = {
            "NLP Pipeline": self.run_unit_tests(),
            "Model Service": self.run_model_tests(),
            "API Endpoints": self.run_api_tests(),
            "Integration": self.run_integration_tests(),
            "Coverage": self.run_coverage()
        }

        all_passed = self.generate_report()

        return 0 if all_passed else 1


if __name__ == "__main__":
    runner = TestRunner()
    exit_code = runner.run_all()
    sys.exit(exit_code)

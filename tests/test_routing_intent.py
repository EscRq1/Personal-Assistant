import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant/src"))
from adaptive_routing.routing_intent import routing_intent, shell_intent


class RoutingIntentTests(unittest.TestCase):
    def test_shell_commands(self):
        cases = {
            "ls -la": "inspection",
            "cd repo && rg foo | head -30": "inspection",
            "git -C repo diff --stat": "inspection",
            "rg foo 2>&1": "inspection",
            "sed -n '1,100p' app.py": "inspection",
            "cat a\nmkdir b": "modification",
            "cat a; touch b": "modification",
            "printf 'hi' > file": "modification",
            "cat > new.py <<'EOF'\nprint(1)\nEOF": "modification",
            "sed -i 's/old/new/g' file": "modification",
            "git diff --output=file.patch": "modification",
            "find . -delete": "modification",
            "rg foo | tee result.txt": "modification",
            "python -m py_compile app.py": "verification",
            "gcc main.c -o main": "verification",
            "gcc main.c -o main > build.log": "verification",
            "python -m py_compile app.py > compile.log": "verification",
            "git apply --check changes.patch": "verification",
            "npm run build": "verification",
            "pytest -q": "verification",
            "python -c \"from pathlib import Path; print(Path('a').read_text())\"": "inspection",
            "python -c \"open('a','w').write('x')\"": "modification",
            "python - <<'PY'\nfrom pathlib import Path\nprint(Path('a').read_text())\nPY": "inspection",
            "python - <<'PY'\nfrom pathlib import Path\nPath('a').write_text('x')\nPY": "modification",
            "python opaque.py": "unknown",
            "echo hello": "unknown",
        }
        for command, expected in cases.items():
            with self.subTest(command=command):
                self.assertEqual(shell_intent(command), expected)

    def test_tool_names(self):
        self.assertEqual(routing_intent("repo_inspect", {}), "inspection")
        self.assertEqual(routing_intent("swarm_exec", {"command": "touch app.py"}), "modification")
        self.assertEqual(routing_intent("web_call", {"command": "touch app.py"}), "neutral")


if __name__ == "__main__":
    unittest.main()

"""
Focused regression tests for WP-06:
- A-04: Decorator line spans in line_range and structural decorators in signature;
        ContextAssembler._extract_symbol_source receives decorator lines.
- A-17a: @overload folding into single concrete contract; @<prop>.setter/.deleter
         disambiguation; deletion detection; sanitize_identifier & TestDiscovery compat.
- A-17b: Bounded recursive AST visitor (If, Try, TryStar, With, Match, nested ClassDef);
         TYPE_CHECKING skipped (else visited); closures excluded.
- A-05a: Enriched CLASS signatures; pure method-body edit marks METHOD only; dataclass
         field edit marks CLASS; bootstrap avoids redundant CLASS + METHOD targeting.
"""

from pathlib import Path

from git import Repo

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer
from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import ChangeType, DiffHunk, SymbolContract, SymbolType
from agentic_test.generation.context import ContextAssembler
from agentic_test.planning.rules import evaluate_bootstrap_rules
from agentic_test.reporting.exporter import sanitize_identifier


# ---------------------------------------------------------------------------
# A-04: Decorator spans, signatures, and ContextAssembler slicing
# ---------------------------------------------------------------------------

def test_a04_decorator_spans_signatures_and_context_slicing(tmp_path: Path) -> None:
    source = (
        "from dataclasses import dataclass\n"
        "\n"
        "def plain(x: int) -> int:\n"
        "    return x\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class Item:\n"
        "    name: str\n"
        "\n"
        "    @property\n"
        "    def label(self) -> str:\n"
        "        return self.name.upper()\n"
        "\n"
        "    @staticmethod\n"
        "    def make(name: str) -> 'Item':\n"
        "        return Item(name=name)\n"
    )
    mod_file = tmp_path / "models.py"
    mod_file.write_text(source, encoding="utf-8")

    symbols = PythonASTAnalyzer(root_path=tmp_path).parse_symbols(Path("models.py"), source)
    by_name = {s.qualified_name: s for s in symbols}

    # Undecorated function remains unchanged
    plain = by_name["models.plain"]
    assert plain.line_range == (3, 4)
    assert plain.signature == "def plain(x: int) -> int"

    # Decorated class starts at @dataclass line
    item_cls = by_name["models.Item"]
    assert item_cls.line_range[0] == 6
    assert "@dataclass(frozen=True)" in item_cls.signature

    # Decorated methods start at decorator lines & carry decorators in signature
    label = by_name["models.Item.label"]
    assert label.line_range[0] == 10
    assert "@property" in label.signature

    make = by_name["models.Item.make"]
    assert make.line_range[0] == 14
    assert "@staticmethod" in make.signature

    # ContextAssembler receives decorator lines
    assembler = ContextAssembler(max_token_budget=4000)
    extracted = assembler._extract_symbol_source(label, repo_root=tmp_path)
    assert "@property" in extracted
    assert "def label(self) -> str:" in extracted


# ---------------------------------------------------------------------------
# A-17a: Overload folding, property/setter/deleter disambiguation & compat
# ---------------------------------------------------------------------------

def test_a17a_overload_folding_and_diff_intersection(tmp_path: Path) -> None:
    source = (
        "import typing\n"
        "from typing import overload\n"
        "\n"
        "@overload\n"
        "def parse(val: int) -> int: ...\n"
        "\n"
        "@typing.overload\n"
        "def parse(val: str) -> str: ...\n"
        "\n"
        "def parse(val):\n"
        "    return val\n"
    )
    mod_file = tmp_path / "parser.py"
    mod_file.write_text(source, encoding="utf-8")

    analyzer = PythonASTAnalyzer(root_path=tmp_path)
    symbols = analyzer.parse_symbols(Path("parser.py"), source)
    parse_syms = [s for s in symbols if s.qualified_name == "parser.parse"]
    assert len(parse_syms) == 1
    sym = parse_syms[0]
    assert sym.line_range == (4, 11)
    assert "@overload" in sym.signature
    assert "@typing.overload" in sym.signature
    assert "def parse(val)" in sym.signature

    # Editing an @overload stub line marks the concrete symbol affected
    hunk = DiffHunk(
        file_path=Path("parser.py"),
        old_start=5,
        old_lines=1,
        new_start=5,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="@@ -5,1 +5,1 @@\n-def parse(val: int) -> int: ...\n+def parse(val: int) -> float: ...",
    )
    affected = analyzer.resolve_affected_symbols(symbols, [hunk])
    assert [s.qualified_name for s in affected] == ["parser.parse"]

    # ContextAssembler receives real body, not just '...'
    extracted = ContextAssembler(max_token_budget=4000)._extract_symbol_source(sym, repo_root=tmp_path)
    assert "return val" in extracted


def test_a17a_property_setter_deleter_names_deletion_and_discovery_compat(tmp_path: Path) -> None:
    repo_dir = tmp_path / "prop_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)

    acc_code_v1 = (
        "class Account:\n"
        "    def __init__(self, balance: int) -> None:\n"
        "        self._balance = balance\n"
        "\n"
        "    @property\n"
        "    def balance(self) -> int:\n"
        "        return self._balance\n"
        "\n"
        "    @balance.setter\n"
        "    def balance(self, value: int) -> None:\n"
        "        self._balance = value\n"
        "\n"
        "    @balance.deleter\n"
        "    def balance(self) -> None:\n"
        "        self._balance = 0\n"
    )
    acc_file = repo_dir / "src" / "account.py"
    acc_file.write_text(acc_code_v1, encoding="utf-8")
    test_file = repo_dir / "tests" / "test_account.py"
    test_file.write_text(
        "from account import Account\n"
        "def test_balance():\n"
        "    a = Account(1)\n"
        "    assert a.balance == 1\n",
        encoding="utf-8",
    )

    repo = Repo.init(repo_dir)
    repo.index.add(["src/account.py", "tests/test_account.py"])
    base_sha = repo.index.commit("Initial").hexsha

    symbols = PythonASTAnalyzer(root_path=repo_dir).parse_symbols(Path("src/account.py"), acc_code_v1)
    qnames = [s.qualified_name for s in symbols]
    assert len(qnames) == len(set(qnames)), f"Duplicate qualnames found: {qnames}"
    assert "account.Account.balance" in qnames
    assert "account.Account.balance.setter" in qnames
    assert "account.Account.balance.deleter" in qnames

    # sanitize_identifier handles .setter / .deleter cleanly; TestDiscovery scans tests without error
    assert sanitize_identifier("account.Account.balance.setter") == "account_Account_balance_setter"
    discovery = TestDiscovery(repo_root=repo_dir)
    conv = discovery.scan_test_conventions(test_files=(test_file,))
    assert conv.mocking_style in ("unittest.mock", "pytest-mock", "monkeypatch", "mixed")

    # Deleting @balance.setter records account.Account.balance.setter in deleted_symbols
    acc_code_v2 = (
        "class Account:\n"
        "    def __init__(self, balance: int) -> None:\n"
        "        self._balance = balance\n"
        "\n"
        "    @property\n"
        "    def balance(self) -> int:\n"
        "        return self._balance\n"
        "\n"
        "    @balance.deleter\n"
        "    def balance(self) -> None:\n"
        "        self._balance = 0\n"
    )
    acc_file.write_text(acc_code_v2, encoding="utf-8")
    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "account.Account.balance.setter" in {s.qualified_name for s in snap.deleted_symbols}


# ---------------------------------------------------------------------------
# A-17b: Nested blocks, TYPE_CHECKING skip (else kept), closure exclusion
# ---------------------------------------------------------------------------

def test_a17b_bounded_block_visitor_and_exclusions() -> None:
    source = (
        "import sys\n"
        "from typing import TYPE_CHECKING\n"
        "\n"
        "if TYPE_CHECKING:\n"
        "    def type_only() -> None: ...\n"
        "else:\n"
        "    def runtime_else() -> int:\n"
        "        return 1\n"
        "\n"
        "try:\n"
        "    import missing_mod\n"
        "except ImportError:\n"
        "    def fallback() -> int:\n"
        "        return 2\n"
        "\n"
        "if sys.platform == 'win32':\n"
        "    def platform_fn() -> int:\n"
        "        return 1\n"
        "else:\n"
        "    def platform_fn() -> int:\n"
        "        return 2\n"
        "\n"
        "class Outer:\n"
        "    class Inner:\n"
        "        def validate(self) -> bool:\n"
        "            return True\n"
        "\n"
        "def outer_fn() -> int:\n"
        "    def inner_closure() -> int:\n"
        "        return 42\n"
        "    return inner_closure()\n"
    )
    symbols = PythonASTAnalyzer().parse_symbols(Path("blocks.py"), source)
    qnames = [s.qualified_name for s in symbols]
    assert len(qnames) == len(set(qnames)), f"Duplicate qualnames: {qnames}"
    assert "blocks.runtime_else" in qnames
    assert "blocks.fallback" in qnames
    assert "blocks.platform_fn" in qnames
    assert "blocks.Outer.Inner" in qnames
    assert "blocks.Outer.Inner.validate" in qnames
    assert "blocks.outer_fn" in qnames
    assert "blocks.type_only" not in qnames
    assert "blocks.outer_fn.inner_closure" not in qnames
    assert not any("inner_closure" in q for q in qnames)


# ---------------------------------------------------------------------------
# A-05a: Enriched CLASS signatures, method-only edit vs dataclass field edit
# ---------------------------------------------------------------------------

def test_a05a_class_signature_and_method_vs_field_affectedness() -> None:
    source = (
        "from dataclasses import dataclass\n"
        "\n"
        "class Plain:\n"
        "    VALUE = 1\n"
        "\n"
        "class BankAccount(object):\n"
        "    def __init__(self, balance: int = 0) -> None:\n"
        "        self.balance = balance\n"
        "\n"
        "    def deposit(self, amount: int) -> None:\n"
        "        self.balance += amount\n"
        "\n"
        "@dataclass\n"
        "class Config:\n"
        "    retries: int = 3\n"
        "\n"
        "    def is_valid(self) -> bool:\n"
        "        return self.retries >= 0\n"
    )
    analyzer = PythonASTAnalyzer()
    symbols = analyzer.parse_symbols(Path("acct.py"), source)
    by_name = {s.qualified_name: s for s in symbols}

    # Plain class unchanged; BankAccount enriched with base and __init__ args
    assert by_name["acct.Plain"].signature == "class Plain"
    assert "class BankAccount(object)" in by_name["acct.BankAccount"].signature
    assert "__init__(self, balance: int=0)" in by_name["acct.BankAccount"].signature

    # Pure method-body edit inside deposit (line 11) marks METHOD only
    hunk_method = DiffHunk(
        file_path=Path("acct.py"),
        old_start=11,
        old_lines=1,
        new_start=11,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="@@ -11,1 +11,1 @@\n-        self.balance += amount\n+        self.balance += max(amount, 0)",
    )
    affected_method = analyzer.resolve_affected_symbols(symbols, [hunk_method])
    assert [s.qualified_name for s in affected_method] == ["acct.BankAccount.deposit"]

    # Dataclass field edit (line 15) falls outside child methods -> marks CLASS affected
    hunk_field = DiffHunk(
        file_path=Path("acct.py"),
        old_start=15,
        old_lines=1,
        new_start=15,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="@@ -15,1 +15,1 @@\n-    retries: int = 3\n+    retries: int = 5",
    )
    affected_field = analyzer.resolve_affected_symbols(symbols, [hunk_field])
    assert [s.qualified_name for s in affected_field] == ["acct.Config"]

    # Bootstrap rules avoid redundantly targeting both CLASS and its child METHODs
    decision = evaluate_bootstrap_rules(
        all_symbols=symbols,
        positively_associated_symbols=set(),
        symbol_to_test_files={},
        max_bootstrap_targets=20,
    )
    boot_names = {s.qualified_name for s in decision.target_symbols}
    assert "acct.Plain" in boot_names  # no methods -> still targeted
    assert "acct.BankAccount" not in boot_names  # has methods -> skipped
    assert "acct.BankAccount.deposit" in boot_names
    assert "acct.Config" not in boot_names  # has methods -> skipped
    assert "acct.Config.is_valid" in boot_names

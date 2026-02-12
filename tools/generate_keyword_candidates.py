#!/usr/bin/env python3
"""Generate token candidates from programming keywords, Unicode blocks, and emojis.

Sources:
  1. Programming keywords extracted from TextMate grammars (shiki)
  2. Python builtins and keywords
  3. C/C++ keywords and common STL identifiers
  4. Unicode block probing (systematic)
  5. Emoji sequences

For each keyword, generates variants:
  - raw: `function`
  - space-prefixed: ` function`
  - trailing space: `function `
  - with parens: `function(`
  - UPPER: `FUNCTION`, ` FUNCTION`
  - common code patterns: `function(`, `.function`, `_function`

Usage:
    # Generate all keyword candidates (no API calls)
    uv run tools/generate_keyword_candidates.py --sources keywords --output candidates.txt

    # Generate and probe keywords
    uv run tools/generate_keyword_candidates.py --sources keywords --probe

    # Unicode blocks
    uv run tools/generate_keyword_candidates.py --sources unicode --probe

    # Emojis
    uv run tools/generate_keyword_candidates.py --sources emoji --probe

    # Everything
    uv run tools/generate_keyword_candidates.py --sources keywords,unicode,emoji --probe

Requires ANTHROPIC_API_KEY for --probe mode.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

VOCAB_PATH = Path(__file__).parent.parent / "vocab.json"
SHIKI_DIR = Path(
    "/Users/clay/source/zold/cinch/website/cinch-website/"
    "node_modules/shiki/languages"
)

# ── Python keywords and builtins ──────────────────────────────────────

PYTHON_KEYWORDS = [
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
]

PYTHON_BUILTINS = [
    "abs", "all", "any", "ascii", "bin", "bool", "breakpoint", "bytearray",
    "bytes", "callable", "chr", "classmethod", "compile", "complex",
    "delattr", "dict", "dir", "divmod", "enumerate", "eval", "exec",
    "filter", "float", "format", "frozenset", "getattr", "globals",
    "hasattr", "hash", "help", "hex", "id", "input", "int", "isinstance",
    "issubclass", "iter", "len", "list", "locals", "map", "max",
    "memoryview", "min", "next", "object", "oct", "open", "ord", "pow",
    "print", "property", "range", "repr", "reversed", "round", "set",
    "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super",
    "tuple", "type", "vars", "zip",
    # Common stdlib
    "argparse", "asyncio", "collections", "dataclasses", "datetime",
    "functools", "hashlib", "itertools", "json", "logging", "math", "os",
    "pathlib", "pickle", "random", "re", "shutil", "socket", "sqlite3",
    "subprocess", "sys", "tempfile", "threading", "time", "typing",
    "unittest", "urllib",
    # Common types/patterns
    "self", "cls", "__init__", "__name__", "__main__", "__all__",
    "__file__", "__doc__", "__dict__", "__str__", "__repr__", "__len__",
    "__getitem__", "__setitem__", "__delitem__", "__contains__",
    "__enter__", "__exit__", "__call__", "__iter__", "__next__",
    "TypeError", "ValueError", "KeyError", "IndexError", "AttributeError",
    "RuntimeError", "FileNotFoundError", "ImportError", "StopIteration",
    "Exception", "BaseException", "NotImplementedError", "OSError",
]

# ── C/C++ keywords and common identifiers ────────────────────────────

CPP_KEYWORDS = [
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand",
    "bitor", "bool", "break", "case", "catch", "char", "char8_t",
    "char16_t", "char32_t", "class", "compl", "concept", "const",
    "consteval", "constexpr", "constinit", "const_cast", "continue",
    "co_await", "co_return", "co_yield", "decltype", "default", "delete",
    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export",
    "extern", "false", "float", "for", "friend", "goto", "if", "inline",
    "int", "long", "mutable", "namespace", "new", "noexcept", "not",
    "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected",
    "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw",
    "true", "try", "typedef", "typeid", "typename", "union", "unsigned",
    "using", "virtual", "void", "volatile", "wchar_t", "while", "xor",
    "xor_eq",
    # Common STL
    "std", "string", "vector", "map", "set", "pair", "tuple",
    "unordered_map", "unordered_set", "shared_ptr", "unique_ptr",
    "weak_ptr", "optional", "variant", "any", "array", "deque",
    "forward_list", "list", "priority_queue", "queue", "stack",
    "bitset", "valarray", "span", "string_view",
    "cout", "cerr", "cin", "endl", "nullptr_t", "size_t", "ptrdiff_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t",
    "begin", "end", "size", "empty", "push_back", "emplace_back",
    "insert", "erase", "find", "count", "contains", "reserve", "resize",
    "clear", "swap", "front", "back", "data", "at",
    "make_shared", "make_unique", "make_pair", "make_tuple",
    "move", "forward", "swap", "exchange",
    "sort", "stable_sort", "partial_sort", "nth_element",
    "lower_bound", "upper_bound", "equal_range", "binary_search",
    "min", "max", "clamp", "abs",
    "transform", "for_each", "copy", "fill", "generate",
    "accumulate", "reduce", "inner_product",
    "filesystem", "ifstream", "ofstream", "fstream", "stringstream",
    "ostringstream", "istringstream",
    "mutex", "lock_guard", "unique_lock", "shared_lock",
    "thread", "async", "future", "promise",
    "assert", "static_assert",
    "include", "define", "ifdef", "ifndef", "endif", "pragma",
    # Common macros
    "NULL", "EOF", "STDIN", "STDOUT", "STDERR",
    "INT_MAX", "INT_MIN", "UINT_MAX", "LONG_MAX", "LONG_MIN",
    "SIZE_MAX", "CHAR_MAX", "CHAR_MIN",
    "EXIT_SUCCESS", "EXIT_FAILURE",
    "TRUE", "FALSE",
]

# ── Other language keywords ──────────────────────────────────────────

JAVASCRIPT_KEYWORDS = [
    "abstract", "arguments", "async", "await", "boolean", "break", "byte",
    "case", "catch", "char", "class", "const", "continue", "debugger",
    "default", "delete", "do", "double", "else", "enum", "eval", "export",
    "extends", "false", "final", "finally", "float", "for", "function",
    "goto", "if", "implements", "import", "in", "instanceof", "int",
    "interface", "let", "long", "native", "new", "null", "of", "package",
    "private", "protected", "public", "return", "short", "static",
    "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "true", "try", "typeof", "undefined", "var", "void",
    "volatile", "while", "with", "yield",
    # Common APIs
    "console", "document", "window", "global", "process", "module",
    "require", "exports", "Promise", "Symbol", "Proxy", "Reflect",
    "Array", "Object", "String", "Number", "Boolean", "Function",
    "RegExp", "Date", "Error", "Map", "Set", "WeakMap", "WeakSet",
    "JSON", "Math", "Intl", "ArrayBuffer", "DataView", "Float32Array",
    "Float64Array", "Int8Array", "Int16Array", "Int32Array",
    "Uint8Array", "Uint16Array", "Uint32Array",
    "fetch", "Response", "Request", "Headers", "URL", "URLSearchParams",
    "setTimeout", "setInterval", "clearTimeout", "clearInterval",
    "addEventListener", "removeEventListener", "querySelector",
    "querySelectorAll", "getElementById", "createElement",
    "appendChild", "removeChild", "innerHTML", "textContent",
    "className", "classList", "style", "getAttribute", "setAttribute",
    "prototype", "constructor", "toString", "valueOf", "hasOwnProperty",
    "length", "push", "pop", "shift", "unshift", "splice", "slice",
    "concat", "join", "reverse", "sort", "filter", "map", "reduce",
    "forEach", "find", "findIndex", "includes", "indexOf", "every",
    "some", "flat", "flatMap", "entries", "keys", "values",
    "then", "catch", "finally", "resolve", "reject", "all", "race",
    "allSettled", "any",
]

RUST_KEYWORDS = [
    "as", "async", "await", "break", "const", "continue", "crate",
    "dyn", "else", "enum", "extern", "false", "fn", "for", "if",
    "impl", "in", "let", "loop", "match", "mod", "move", "mut",
    "pub", "ref", "return", "self", "Self", "static", "struct",
    "super", "trait", "true", "type", "unsafe", "use", "where",
    "while", "yield",
    # Common types/traits
    "Option", "Result", "Some", "None", "Ok", "Err",
    "Vec", "String", "Box", "Rc", "Arc", "Cell", "RefCell",
    "HashMap", "HashSet", "BTreeMap", "BTreeSet",
    "Mutex", "RwLock", "Condvar",
    "Clone", "Copy", "Debug", "Default", "Display", "Drop",
    "Eq", "Hash", "Ord", "PartialEq", "PartialOrd",
    "Send", "Sync", "Unpin", "Sized",
    "From", "Into", "TryFrom", "TryInto",
    "Iterator", "IntoIterator", "FromIterator",
    "Read", "Write", "Seek", "BufRead", "BufWriter",
    "PathBuf", "Path", "OsStr", "OsString",
    "Cow", "Borrow", "ToOwned", "AsRef", "AsMut",
    "println", "eprintln", "format", "write", "writeln",
    "vec", "assert", "assert_eq", "assert_ne", "debug_assert",
    "todo", "unimplemented", "unreachable", "panic",
    "derive", "allow", "deny", "warn", "cfg", "test",
    "usize", "isize", "u8", "u16", "u32", "u64", "u128",
    "i8", "i16", "i32", "i64", "i128", "f32", "f64",
    "bool", "char", "str",
    "unwrap", "expect", "map", "and_then", "or_else",
    "is_some", "is_none", "is_ok", "is_err",
    "iter", "into_iter", "collect", "filter", "fold",
    "len", "is_empty", "contains", "push", "pop", "insert",
    "remove", "get", "entry", "or_insert",
    "to_string", "to_owned", "as_ref", "as_mut",
    "tokio", "async_trait", "serde", "anyhow", "thiserror",
    "clap", "tracing",
]

GO_KEYWORDS = [
    "break", "case", "chan", "const", "continue", "default", "defer",
    "else", "fallthrough", "for", "func", "go", "goto", "if", "import",
    "interface", "map", "package", "range", "return", "select", "struct",
    "switch", "type", "var",
    # Common builtins/types
    "append", "cap", "close", "complex", "copy", "delete", "imag",
    "len", "make", "new", "panic", "print", "println", "real", "recover",
    "bool", "byte", "complex64", "complex128", "error", "float32",
    "float64", "int", "int8", "int16", "int32", "int64", "rune",
    "string", "uint", "uint8", "uint16", "uint32", "uint64", "uintptr",
    "true", "false", "nil", "iota",
    "fmt", "context", "http", "json", "io", "os", "sync", "time",
    "errors", "strings", "strconv", "bytes", "regexp", "sort",
    "Println", "Printf", "Sprintf", "Fprintf", "Errorf",
    "Marshal", "Unmarshal", "NewReader", "NewWriter",
    "Context", "Background", "WithCancel", "WithTimeout",
    "Mutex", "RWMutex", "WaitGroup", "Once",
    "Handler", "HandleFunc", "ListenAndServe",
]

JAVA_KEYWORDS = [
    "abstract", "assert", "boolean", "break", "byte", "case", "catch",
    "char", "class", "const", "continue", "default", "do", "double",
    "else", "enum", "extends", "final", "finally", "float", "for",
    "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "null", "package", "private",
    "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "try", "void", "volatile", "while",
    # Common types
    "String", "Integer", "Long", "Double", "Float", "Boolean", "Byte",
    "Character", "Short", "Object", "Class", "System", "Runtime",
    "Thread", "Runnable", "Callable", "Future", "CompletableFuture",
    "List", "ArrayList", "LinkedList", "Map", "HashMap", "TreeMap",
    "Set", "HashSet", "TreeSet", "Queue", "Deque", "Stack",
    "Collection", "Collections", "Arrays", "Stream", "Optional",
    "Iterator", "Iterable", "Comparable", "Comparator",
    "Exception", "RuntimeException", "IOException", "NullPointerException",
    "IllegalArgumentException", "IllegalStateException",
    "Override", "Deprecated", "SuppressWarnings", "FunctionalInterface",
    "Nullable", "NonNull", "NotNull",
    "assertEquals", "assertTrue", "assertFalse", "assertNull",
    "assertNotNull", "assertThrows",
    "println", "printf", "format",
    "toString", "equals", "hashCode", "compareTo", "clone",
    "length", "size", "isEmpty", "contains", "get", "put", "add",
    "remove", "clear", "toArray", "stream", "forEach",
]

TYPESCRIPT_EXTRA = [
    "any", "never", "unknown", "void", "undefined", "null",
    "keyof", "typeof", "infer", "extends", "implements",
    "readonly", "abstract", "declare", "namespace", "module",
    "type", "interface", "enum", "as", "is", "asserts",
    "Partial", "Required", "Readonly", "Record", "Pick", "Omit",
    "Exclude", "Extract", "NonNullable", "ReturnType", "Parameters",
    "InstanceType", "Awaited", "Promise",
    "React", "useState", "useEffect", "useRef", "useCallback",
    "useMemo", "useContext", "useReducer",
    "Component", "Fragment", "createElement", "render",
    "props", "state", "children", "className", "onClick",
    "onChange", "onSubmit", "preventDefault", "target", "value",
]

# ── Common across all languages ──────────────────────────────────────

COMMON_IDENTIFIERS = [
    # HTTP/web
    "GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS",
    "HTTP", "HTTPS", "URL", "URI", "API", "REST", "GraphQL",
    "JSON", "XML", "HTML", "CSS", "SVG", "PDF",
    "Authorization", "Content-Type", "Accept", "Cookie",
    "localhost", "port", "host", "path", "query", "params",
    "request", "response", "status", "header", "body",
    # Database
    "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE",
    "CREATE", "DROP", "ALTER", "TABLE", "INDEX", "VIEW",
    "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "CROSS",
    "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET",
    "AND", "OR", "NOT", "IN", "BETWEEN", "LIKE", "IS", "NULL",
    "PRIMARY", "FOREIGN", "KEY", "UNIQUE", "CHECK", "DEFAULT",
    "CASCADE", "REFERENCES", "CONSTRAINT",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "DISTINCT",
    "BEGIN", "COMMIT", "ROLLBACK", "TRANSACTION",
    "VARCHAR", "INTEGER", "BOOLEAN", "TIMESTAMP", "TEXT", "BLOB",
    # Config/DevOps
    "true", "false", "null", "undefined", "nil",
    "name", "version", "description", "author", "license",
    "dependencies", "devDependencies", "scripts", "main",
    "Dockerfile", "docker", "compose", "kubernetes", "helm",
    "nginx", "apache", "redis", "postgres", "mysql", "mongo",
    "github", "gitlab", "bitbucket",
    "build", "test", "deploy", "release", "install",
    "debug", "info", "warn", "error", "fatal", "trace",
    "TODO", "FIXME", "HACK", "NOTE", "XXX", "BUG",
    "README", "LICENSE", "CHANGELOG", "CONTRIBUTING",
    "deprecated", "experimental", "internal", "stable",
]


def extract_keywords_from_tmlanguage(path: Path) -> set[str]:
    """Extract keyword-like strings from a TextMate grammar file."""
    keywords = set()
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return keywords

    def walk(obj: object) -> None:
        if isinstance(obj, dict):
            # Look for keyword patterns in "match" and "begin" fields
            for key in ("match", "begin", "end"):
                if key in obj and isinstance(obj[key], str):
                    # Extract words from regex alternations like (if|else|for|while)
                    pattern = obj[key]
                    # Find (?:word1|word2|...) or (word1|word2|...)
                    for m in re.finditer(
                        r"\((?:\?:)?([a-zA-Z_]\w*(?:\|[a-zA-Z_]\w*){2,})\)",
                        pattern,
                    ):
                        words = m.group(1).split("|")
                        for w in words:
                            if re.match(r"^[a-zA-Z_]\w*$", w) and len(w) >= 2:
                                keywords.add(w)
                    # Also try \\b(word1|word2|...)\\b patterns
                    for m in re.finditer(
                        r"\\b\((?:\?:)?([a-zA-Z_]\w*(?:\|[a-zA-Z_]\w*){2,})\)\\b",
                        pattern,
                    ):
                        words = m.group(1).split("|")
                        for w in words:
                            if re.match(r"^[a-zA-Z_]\w*$", w) and len(w) >= 2:
                                keywords.add(w)
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return keywords


def generate_keyword_variants(base_keywords: set[str]) -> set[str]:
    """Generate high-probability BPE variants of each keyword.

    Only generates variants that are likely to be single BPE tokens:
    - Raw keyword and space-prefixed (the two most common BPE patterns)
    - UPPER only for short keywords (BPE tends to merge short UPPER words)
    - First-letter capitalized (not .title() which mangles compound words)

    Avoids garbage like `function(`, `.function`, `Controllermarker` which
    are never single BPE tokens.
    """
    variants = set()
    for kw in base_keywords:
        # Skip anything that's clearly not a plausible BPE token
        if len(kw) > 20 or not kw.strip():
            continue

        variants.add(kw)
        variants.add(" " + kw)           # space-prefix (BPE word boundary)

        # First-letter capitalized (not .title() which mangles compounds)
        if kw[0].islower():
            cap = kw[0].upper() + kw[1:]
            variants.add(cap)
            variants.add(" " + cap)

        # UPPER only for short words (<=8 chars) — longer UPPER words
        # are usually multi-token
        if len(kw) <= 8 and kw != kw.upper():
            variants.add(kw.upper())
            variants.add(" " + kw.upper())

        # Lowercase variant for keywords that came in as Title/UPPER
        if kw[0].isupper():
            low = kw.lower()
            variants.add(low)
            variants.add(" " + low)

    return variants


def generate_unicode_candidates() -> list[str]:
    """Systematic Unicode probing — single codepoints and common pairs."""
    candidates = []

    # Single codepoints: Latin Extended, Greek, Cyrillic, CJK common,
    # Arabic, Devanagari, Thai, Korean, Japanese kana, symbols
    ranges = [
        (0x00C0, 0x024F),   # Latin Extended-A/B
        (0x0370, 0x03FF),   # Greek and Coptic
        (0x0400, 0x04FF),   # Cyrillic
        (0x0500, 0x052F),   # Cyrillic Supplement
        (0x0530, 0x058F),   # Armenian
        (0x0590, 0x05FF),   # Hebrew
        (0x0600, 0x06FF),   # Arabic
        (0x0900, 0x097F),   # Devanagari
        (0x0E00, 0x0E7F),   # Thai
        (0x1100, 0x11FF),   # Hangul Jamo
        (0x2000, 0x206F),   # General Punctuation
        (0x2070, 0x209F),   # Superscripts and Subscripts
        (0x20A0, 0x20CF),   # Currency Symbols
        (0x2100, 0x214F),   # Letterlike Symbols
        (0x2150, 0x218F),   # Number Forms
        (0x2190, 0x21FF),   # Arrows
        (0x2200, 0x22FF),   # Mathematical Operators
        (0x2300, 0x23FF),   # Miscellaneous Technical
        (0x2500, 0x257F),   # Box Drawing
        (0x2580, 0x259F),   # Block Elements
        (0x25A0, 0x25FF),   # Geometric Shapes
        (0x2600, 0x26FF),   # Miscellaneous Symbols
        (0x2700, 0x27BF),   # Dingbats
        (0x2E80, 0x2EFF),   # CJK Radicals Supplement
        (0x3000, 0x303F),   # CJK Symbols and Punctuation
        (0x3040, 0x309F),   # Hiragana
        (0x30A0, 0x30FF),   # Katakana
        (0x3100, 0x312F),   # Bopomofo
        (0x3130, 0x318F),   # Hangul Compatibility Jamo
        (0x4E00, 0x9FFF),   # CJK Unified Ideographs (common subset)
        (0xAC00, 0xD7AF),   # Hangul Syllables
        (0xFE30, 0xFE4F),   # CJK Compatibility Forms
        (0xFF00, 0xFFEF),   # Halfwidth and Fullwidth Forms
    ]

    for start, end in ranges:
        for cp in range(start, end + 1):
            try:
                c = chr(cp)
                candidates.append(c)
                # Space-prefixed variant
                candidates.append(" " + c)
            except (ValueError, OverflowError):
                continue

    # Common multi-codepoint sequences for CJK
    # (pairs of common CJK characters — BPE often merges these)
    common_cjk = list(range(0x4E00, 0x4E50))  # First 80 CJK chars
    for i in range(len(common_cjk)):
        for j in range(len(common_cjk)):
            candidates.append(chr(common_cjk[i]) + chr(common_cjk[j]))

    return candidates


def generate_emoji_candidates() -> list[str]:
    """Generate emoji candidates — single emojis and common sequences."""
    candidates = []

    # Basic emoji ranges
    emoji_ranges = [
        (0x1F600, 0x1F64F),   # Emoticons
        (0x1F300, 0x1F5FF),   # Misc Symbols and Pictographs
        (0x1F680, 0x1F6FF),   # Transport and Map
        (0x1F700, 0x1F77F),   # Alchemical Symbols
        (0x1F780, 0x1F7FF),   # Geometric Shapes Extended
        (0x1F800, 0x1F8FF),   # Supplemental Arrows-C
        (0x1F900, 0x1F9FF),   # Supplemental Symbols and Pictographs
        (0x1FA00, 0x1FA6F),   # Chess Symbols
        (0x1FA70, 0x1FAFF),   # Symbols and Pictographs Extended-A
        (0x2702, 0x27B0),     # Dingbats
        (0xFE00, 0xFE0F),     # Variation Selectors
    ]

    for start, end in emoji_ranges:
        for cp in range(start, end + 1):
            try:
                c = chr(cp)
                candidates.append(c)
                # With variation selector (emoji presentation)
                candidates.append(c + "\uFE0F")
            except (ValueError, OverflowError):
                continue

    # Common standalone emojis (single codepoint)
    common_emojis = [
        "😀", "😂", "🤣", "😊", "😍", "🥰", "😘", "😎", "🤔", "😏",
        "😢", "😭", "😡", "🤯", "😱", "🥺", "😴", "🤢", "🤮", "💀",
        "👍", "👎", "👏", "🙌", "🤝", "✌️", "🤞", "👋", "💪", "🙏",
        "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍", "💔", "❣️",
        "⭐", "🌟", "✨", "💫", "🔥", "💥", "💯", "🎉", "🎊", "🏆",
        "✅", "❌", "⚠️", "🚫", "❗", "❓", "💡", "🔑", "🔒", "🔓",
        "📌", "📎", "📝", "📋", "📊", "📈", "📉", "🔍", "🔎", "🔗",
        "🏠", "🏢", "🏗️", "🌍", "🌎", "🌏", "🗺️", "🧭", "🏔️", "🌋",
        "🚀", "✈️", "🚗", "🚌", "🚂", "🛳️", "🚲", "🏍️", "🛸", "⛵",
        "🐶", "🐱", "🐻", "🦊", "🦁", "🐮", "🐷", "🐸", "🐵", "🦄",
        "🍎", "🍕", "🍔", "🌮", "🍣", "🍜", "☕", "🍺", "🍷", "🧁",
        "⚽", "🏀", "🎾", "🏈", "⚾", "🎯", "🎮", "🎲", "♟️", "🎸",
        "👤", "👥", "👶", "👦", "👧", "👨", "👩", "🧑", "👴", "👵",
    ]
    candidates.extend(common_emojis)

    # Skin tone modifiers
    skin_tones = ["\U0001F3FB", "\U0001F3FC", "\U0001F3FD", "\U0001F3FE", "\U0001F3FF"]
    base_emojis_for_skin = ["👍", "👎", "👋", "✌", "🤞", "💪", "🙏", "👏",
                            "👤", "👶", "👦", "👧", "👨", "👩", "🧑", "👴", "👵"]
    for base in base_emojis_for_skin:
        for tone in skin_tones:
            candidates.append(base + tone)

    # Common ZWJ sequences (family, profession, etc.)
    zwj = "\u200D"
    zwj_sequences = [
        "👨" + zwj + "💻",   # man technologist
        "👩" + zwj + "💻",   # woman technologist
        "👨" + zwj + "🔬",   # man scientist
        "👩" + zwj + "🔬",   # woman scientist
        "👨" + zwj + "🚀",   # man astronaut
        "👩" + zwj + "🚀",   # woman astronaut
        "👨" + zwj + "🍳",   # man cook
        "👩" + zwj + "🍳",   # woman cook
        "🏳️" + zwj + "🌈",   # rainbow flag
        "👁️" + zwj + "🗨️",   # eye in speech bubble
    ]
    candidates.extend(zwj_sequences)

    # Flag sequences (regional indicator pairs)
    ri_base = 0x1F1E6  # Regional Indicator Symbol Letter A
    common_countries = [
        "US", "GB", "CA", "AU", "DE", "FR", "ES", "IT", "JP", "KR",
        "CN", "IN", "BR", "MX", "RU", "UA", "PL", "NL", "SE", "NO",
        "DK", "FI", "CH", "AT", "BE", "PT", "IE", "NZ", "ZA", "AR",
        "CL", "CO", "PE", "EG", "NG", "KE", "TH", "VN", "PH", "ID",
        "MY", "SG", "TW", "HK", "IL", "TR", "SA", "AE", "PK",
    ]
    for code in common_countries:
        flag = chr(ri_base + ord(code[0]) - ord("A")) + chr(ri_base + ord(code[1]) - ord("A"))
        candidates.append(flag)

    return candidates


def load_vocab(path: Path = VOCAB_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate keyword/unicode/emoji token candidates"
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="keywords,unicode,emoji",
        help="Comma-separated: keywords,unicode,emoji (default: all)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--rpm", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    args = parser.parse_args()

    sources = set(args.sources.split(","))
    data = load_vocab(args.vocab)
    verified = set(data["verified"])
    checked = set(data["checked"])
    known = verified | checked

    all_candidates = []

    if "keywords" in sources:
        # Collect base keywords from all sources
        base_keywords: set[str] = set()

        # Built-in language keywords
        for kw_list in [
            PYTHON_KEYWORDS, PYTHON_BUILTINS, CPP_KEYWORDS,
            JAVASCRIPT_KEYWORDS, RUST_KEYWORDS, GO_KEYWORDS,
            JAVA_KEYWORDS, TYPESCRIPT_EXTRA, COMMON_IDENTIFIERS,
        ]:
            base_keywords.update(kw_list)

        # TextMate grammars
        if SHIKI_DIR.exists():
            tm_keywords: set[str] = set()
            for p in SHIKI_DIR.glob("*.tmLanguage.json"):
                tm_keywords |= extract_keywords_from_tmlanguage(p)
            print(
                f"TextMate grammars: {len(tm_keywords):,} keywords "
                f"from {len(list(SHIKI_DIR.glob('*.tmLanguage.json')))} files",
                file=sys.stderr,
            )
            base_keywords |= tm_keywords
        else:
            print(f"Shiki dir not found: {SHIKI_DIR}", file=sys.stderr)

        print(f"Base keywords: {len(base_keywords):,}", file=sys.stderr)

        # Generate variants
        variants = generate_keyword_variants(base_keywords)

        # Filter against known
        new_kw = [v for v in sorted(variants) if v not in known]
        print(f"Keyword candidates (after filter): {len(new_kw):,}", file=sys.stderr)
        all_candidates.extend(new_kw)

    if "unicode" in sources:
        unicode_raw = generate_unicode_candidates()
        new_uni = [c for c in unicode_raw if c not in known]
        print(f"Unicode candidates (after filter): {len(new_uni):,}", file=sys.stderr)
        all_candidates.extend(new_uni)

    if "emoji" in sources:
        emoji_raw = generate_emoji_candidates()
        new_emoji = [c for c in emoji_raw if c not in known]
        print(f"Emoji candidates (after filter): {len(new_emoji):,}", file=sys.stderr)
        all_candidates.extend(new_emoji)

    # Deduplicate
    seen = set()
    deduped = []
    for c in all_candidates:
        if c not in seen:
            seen.add(c)
            deduped.append(c)

    print(
        f"Total unique: {len(deduped):,} "
        f"(~{len(deduped) / 2000:.0f} min at 2K RPM)",
        file=sys.stderr,
    )

    if args.output:
        with open(args.output, "w") as f:
            for c in deduped:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"Written to {args.output}", file=sys.stderr)

    if args.probe:
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
            sys.exit(1)

        import asyncio
        asyncio.run(_probe(deduped, args))

    if not args.output and not args.probe:
        for c in deduped:
            print(json.dumps(c, ensure_ascii=False))


async def _probe(candidates: list[str], args: argparse.Namespace) -> None:
    """Probe candidates using sandwich method."""
    import asyncio
    import time
    from datetime import datetime, timezone

    import anthropic
    import httpx

    # Import from sibling
    sys.path.insert(0, str(Path(__file__).parent))
    from recheck_vocab import RateLimiter, probe_one

    MODEL = "claude-sonnet-4-20250514"
    SANDWICH_CHAR = "§"
    RESULTS_DIR = Path(__file__).parent.parent / "results"
    RESULTS_DIR.mkdir(exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"keywords_{ts}.jsonl"

    http_client = httpx.AsyncClient(http2=True)
    client = anthropic.AsyncAnthropic(http_client=http_client)
    rate_limiter = RateLimiter(args.rpm)

    resp = await client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": SANDWICH_CHAR + SANDWICH_CHAR}],
    )
    baseline = resp.input_tokens
    print(f"Sandwich baseline: {baseline}", file=sys.stderr)

    semaphore = asyncio.Semaphore(args.concurrency)
    hits = 0
    errors = 0
    probed = 0
    total = len(candidates)
    start_time = time.monotonic()

    out_f = open(out_path, "a")

    async def process_one(candidate: str) -> None:
        nonlocal hits, errors, probed
        async with semaphore:
            result = await probe_one(client, candidate, baseline, rate_limiter)

        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
        out_f.flush()

        probed += 1
        if result.get("is_single"):
            hits += 1
        if result.get("error"):
            errors += 1

        if probed % 500 == 0 or result.get("is_single"):
            elapsed = time.monotonic() - start_time
            rate = probed / elapsed * 60 if elapsed > 0 else 0
            remaining = (total - probed) / rate if rate > 0 else 0
            pct = probed / total * 100
            hit_rate = hits / probed * 100 if probed > 0 else 0

            if result.get("is_single"):
                print(
                    f"  HIT: {repr(result['candidate']):>30s} "
                    f"[{probed:,}/{total:,} ({pct:.1f}%) "
                    f"hits={hits} ({hit_rate:.1f}%) "
                    f"{rate:.0f} RPM, ~{remaining:.0f} min left]",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  [{probed:,}/{total:,} ({pct:.1f}%) "
                    f"hits={hits} ({hit_rate:.1f}%) "
                    f"{rate:.0f} RPM, ~{remaining:.0f} min left]",
                    file=sys.stderr,
                )

    tasks = [process_one(c) for c in candidates]
    await asyncio.gather(*tasks)

    out_f.close()
    await client.close()
    await http_client.aclose()

    elapsed = time.monotonic() - start_time
    print(f"\n{'=' * 60}", file=sys.stderr)
    print(
        f"Completed: {probed:,} probed in {elapsed / 60:.1f} min "
        f"({probed / elapsed * 60:.0f} RPM effective)",
        file=sys.stderr,
    )
    if probed > 0:
        print(f"Hits: {hits:,} ({hits / probed * 100:.1f}%)", file=sys.stderr)
    print(f"Errors: {errors:,}", file=sys.stderr)
    print(f"Results: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

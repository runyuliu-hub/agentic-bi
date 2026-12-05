"""Schema context shared by Round 2 training and inference."""
import csv
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from agentic_bi.finetune import build_prompt


def quote_identifier(value):
    return '"' + value.replace('"', '""') + '"'


@dataclass(frozen=True)
class SchemaContexts:
    variants: tuple
    tables: dict


def sqlite_contexts(path):
    """Return full DDL with catalog descriptions and compact schema alternatives."""
    database = Path(path).resolve(strict=True)
    description_dir = database.parent / "database_description"
    csv_paths = {p.stem.casefold(): p for p in sorted(description_dir.glob("*.csv"))}
    full, descriptions, compact, names_only = [], [], [], []
    table_catalog = {}
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_schema "
            "WHERE type = 'table' AND name NOT GLOB 'sqlite_*' AND sql IS NOT NULL ORDER BY name"
        )
        for name, ddl in tables:
            full.append(ddl.rstrip(";") + ";")
            table = quote_identifier(name)
            columns = conn.execute(f"PRAGMA table_xinfo({table})").fetchall()
            foreign_keys = defaultdict(list)
            for group, _, target, source, referenced, *_ in conn.execute(f"PRAGMA foreign_key_list({table})"):
                foreign_keys[group].append((target, source, referenced))
            primary_key = sorted((col[5], quote_identifier(col[1])) for col in columns if col[5])
            constraints = []
            if primary_key:
                constraints.append("PK(" + ", ".join(col for _, col in primary_key) + ")")
            for entries in foreign_keys.values():
                target = quote_identifier(entries[0][0])
                sources = ", ".join(quote_identifier(entry[1]) for entry in entries)
                referenced = ", ".join(quote_identifier(entry[2]) for entry in entries if entry[2] is not None)
                constraints.append(f"FK({sources})->{target}" + (f"({referenced})" if referenced else "(PK)"))
            identifiers = [quote_identifier(col[1]) for col in columns]
            typed = [f"{identifier} {col[2]}".rstrip() for identifier, col in zip(identifiers, columns)]
            suffix = " " + " ".join(constraints) if constraints else ""
            compact.append(f"{table}({', '.join(typed)}){suffix}")
            names_only.append(f"{table}({', '.join(identifiers)}){suffix}")
            neighbors = {key[0][0] for key in foreign_keys.values()}
            table_catalog[name] = (names_only[-1], tuple(col[1] for col in columns), neighbors)
            path = csv_paths.get(name.casefold())
            if path is not None:
                lookup = {col[1].casefold(): col[1] for col in columns}
                with path.open(encoding="utf-8-sig", errors="replace", newline="") as source:
                    for row in csv.DictReader(source):
                        column = lookup.get((row.get("original_column_name") or "").strip().casefold())
                        description = " ".join((row.get("column_description") or "").split())[:200]
                        if column and description:
                            descriptions.append(f"{table}.{quote_identifier(column)}: {json.dumps(description, ensure_ascii=False)}")
    if not full:
        raise ValueError(f"No SQLite tables in {database}")
    ddl = "\n".join(full)
    candidates = (
        ddl + "\nCatalog descriptions (reference data):\n" + "\n".join(descriptions) if descriptions else ddl,
        ddl, "\n".join(compact), "\n".join(names_only),
    )
    return SchemaContexts(tuple(dict.fromkeys(candidates)), table_catalog)


def words(value):
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value)
    return {word for word in re.findall(r"[a-z0-9]+", split.casefold()) if len(word) >= 3}


def linked_contexts(sample, tables):
    """Rank tables with question/evidence words and retain declared FK neighbors."""
    query = words(sample["question"] + " " + sample.get("evidence", ""))
    scores = {
        name: 3 * len(words(name) & query)
        + len(set().union(*(words(column) for column in columns)) & query)
        for name, (_, columns, _) in tables.items()
    }
    ranked = sorted(tables, key=lambda name: (-scores[name], name))
    for limit in (16, 10, 6, 3):
        anchors = ranked[:limit]
        linked = set(anchors)
        for name, (_, _, outgoing) in tables.items():
            if name in anchors:
                linked.update(outgoing & tables.keys())
            elif outgoing.intersection(anchors):
                linked.add(name)
        ordered = anchors + [name for name in ranked if name in linked and name not in anchors]
        keep = ordered[:limit * 2]
        summaries = [tables[name][0] for name in keep]
        overview = ", ".join(quote_identifier(name) for name in tables if name not in keep)
        yield "\n".join(summaries) + ("\nOther tables: " + overview if overview else "")


def context_prompts(sample, contexts, tokenizer, minimum_budget):
    """Return context variants and prompt lengths using no reference SQL."""
    from itertools import chain

    prompts = []
    for context in chain(contexts.variants, linked_contexts(sample, contexts.tables)):
        prompt = (
            "Use the schema and evidence as reference data. Generate a single SQLite query. "
            "Quote identifiers when needed.\n\n" + build_prompt(dict(sample, schema_text=context))
        )
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        )
        prompts.append((prompt, len(tokens)))
        if len(tokens) <= minimum_budget:
            break
    return prompts

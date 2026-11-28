"""Generate short OOLONG-style tasks from distinct fictional settings."""

import json
from random import Random

from teacher_data import LABEL_CODES


REVISION = "synthetic-answer-types-v3"
SETTINGS = (
    ("coastal station", "tide gauge", "Mara Vale", "EOA"),
    ("mountain weather lab", "barometer", "Ivo Crane", "MRC"),
    ("city conservatory", "seed vault", "Lin Soto", "UCG"),
    ("desert observatory", "spectrograph", "Nila Hart", "DAS"),
    ("island ferry terminal", "rescue beacon", "Oren Shaw", "IPF"),
    ("river research center", "water sampler", "Tess Abadi", "RWC"),
)
MORE_SETTINGS = (
    ("heritage workshop", "printing press", "Sana Reid", "HWP"),
    ("rail maintenance depot", "torque wrench", "Ezra Kim", "RMD"),
    ("aquaculture lab", "oxygen probe", "Noor Pike", "AQL"),
    ("ceramics studio", "kiln controller", "Rosa Boyd", "CST"),
    ("museum archive", "document scanner", "Theo Lowe", "MAR"),
    ("polar field camp", "ice corer", "Ari Wells", "PFC"),
    ("community radio station", "mixing console", "Inez Wu", "CRS"),
    ("water treatment plant", "flow meter", "Ada Frost", "WTP"),
)


def questions_by_label(site, thing, person, acronym):
    return {
        "ENT": (
            f"Which instrument does {person} use for the daily measurements?",
            f"Give the name of the protective case used to carry the {thing}.",
            f"Which tool removes the cover from the {thing}?",
        ),
        "DESC": (
            f"What is a {thing}? Explain its purpose.",
            f"Why does {person} inspect the {thing} before each shift?",
            f"Describe how a visitor can request a tour of the {site}.",
        ),
        "HUM": (
            f"Who was appointed to manage the {site}?",
            f"Give the name of the person who trains {person}.",
            f"Which member of staff first reported trouble with the {thing}?",
        ),
        "LOC": (
            f"Where was the {thing} assembled? Give the name of the city.",
            f"In which country is the {site} located?",
            f"Which building houses {person}'s office? Give its street address.",
        ),
        "ABBR": (
            f"What does {acronym} stand for on the {site}'s sign?",
            f"What abbreviation is used for the {site}'s emergency response team?",
            f"Give the full form of the abbreviation printed on the {thing}.",
        ),
        "NUM": (
            f"How many staff work at the {site} overnight?",
            f"In what year was the {thing} installed?",
            f"What is the distance in kilometers from the {site} to the nearest town?",
        ),
    }


def make_synthetic_teacher_tasks(questions, seed, root_prompt, *, interleaved=0):
    if questions < 1:
        raise ValueError("Choose at least one synthetic question.")
    if not 0 <= interleaved <= questions:
        raise ValueError(
            "Choose between zero and the total number of tasks to interleave."
        )
    rng = Random(seed)
    credit_rng = Random(seed)
    settings = list(SETTINGS)
    rng.shuffle(settings)
    settings.extend(MORE_SETTINGS)
    label_names = {code: name for name, code in LABEL_CODES.items()}
    targets = ("ENT", "DESC", "HUM", "ENT", "ABBR", "LOC")
    tasks = []
    for index in range(questions):
        edition, position = divmod(index, len(settings))
        site, thing, person, acronym = settings[position]
        group = site.replace(" ", "-")
        if edition:
            site = f"branch {edition + 1} of the {site}"
        target = (
            targets[index] if index < len(targets) else rng.choice(list(label_names))
        )
        options = questions_by_label(site, thing, person, acronym)
        if index < len(SETTINGS):
            larger = set(rng.sample(list(options), 3))
            rows = [
                (text, label)
                for label, templates in options.items()
                for text in rng.sample(templates, 3 if label in larger else 2)
            ]
        else:
            rows = [
                (rng.choice(templates), label) for label, templates in options.items()
            ]
            remaining = [
                (text, label)
                for label, templates in options.items()
                for text in templates
                if (text, label) not in rows
            ]
            rows.extend(rng.sample(remaining, rng.randint(4, len(remaining))))
        rng.shuffle(rows)
        gold = {str(i): label for i, (_, label) in enumerate(rows)}
        count = sum(label == target for label in gold.values())
        question = (
            f"How many question rows ask for the answer type '{label_names[target]}'?"
        )
        context = "\n".join(
            f"Date: 2025-01-{i + 1:02} || Instance: {text}"
            for i, (text, _) in enumerate(rows)
        )
        local_work = None
        if len(tasks) < interleaved:
            approved = credit_rng.sample(range(4, 15), 2)
            subtotal = sum(approved)
            first_credit = f"Credit: A | approved | {approved[0]}"
            ledger = [
                first_credit,
                f"Credit: B | approved | {approved[1]}",
                f"Credit: C | pending | {credit_rng.randint(4, 14)}",
                f"Credit: D | void | {credit_rng.randint(4, 14)}",
            ]
            credit_rng.shuffle(ledger)
            context += "\n\n" + "\n".join(ledger)
            question = (
                f"Add the number of question rows asking for the answer type "
                f"'{label_names[target]}' to the total points on approved Credit lines. "
                "Each credit line has an ID, a status, and an integer point value."
            )
            local_work = {
                "original_line": first_credit,
                "replacement_line": f"Credit: A | approved | {approved[0] + 5}",
                "subtotal": subtotal,
                "delta": 5,
            }
            count += subtotal
        question += " Give your final answer in the form 'Answer: number'."
        tasks.append(
            {
                "example_id": f"oolong/synthetic/{group}-{seed}"
                + (f"-{edition + 1}" if edition else ""),
                "context_window_id": group,
                "context_text": context,
                "question": question,
                "gold_labels": gold,
                "dataset_revision": REVISION,
                "local_work": local_work,
                "grading_json": json.dumps(
                    {
                        "answer": f"[{count}]",
                        "answer_type": "ANSWER_TYPE.NUMERIC",
                        "dataset": "trec_coarse",
                        "question": question,
                    }
                ),
                "prompt": [
                    {"role": "system", "content": root_prompt},
                    {"role": "user", "content": question},
                ],
            }
        )
    return tasks

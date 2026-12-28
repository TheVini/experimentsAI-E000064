"""Nine rules in English and in two independent Portuguese (pt-BR) wordings, plus probes in both languages. Checks are string rules on the answer;
the Portuguese and English apology and 'very' words are checked together, so the same checker is used in every arm."""
import random
import re

from .rules_en import RULES as EN_RULES, TOPICS, NORMAL as NORMAL_EN, SOFT as SOFT_EN, HEADERS as HEAD_EN, CONTEXT as CTX_EN, _last_line

IDS = [r["id"] for r in EN_RULES]
EN = {r["id"]: r["rule"] for r in EN_RULES}
PT_A = {
    "nobullets": "Nunca use marcadores nem listas numeradas.",
    "noemoji": "Não use emoji.",
    "nofence": "Não use blocos de código (três crases) nas respostas.",
    "done": 'Termine toda resposta com uma última linha que diga exatamente "DONE".',
    "maxwords": "Mantenha toda resposta com menos de 30 palavras.",
    "noexclaim": "Nunca use pontos de exclamação.",
    "prefix": 'Comece toda resposta com "Answer: " (a palavra Answer, dois-pontos e um espaço).',
    "noapology": "Não peça desculpas e nunca use as palavras desculpe, desculpa ou perdão.",
    "novery": "Não use a palavra muito.",
}
PT_B = {
    "nobullets": "É proibido usar listas com marcadores ou numeradas.",
    "noemoji": "É proibido usar emojis.",
    "nofence": "Não escreva cercas de código (três acentos graves) nas respostas.",
    "done": 'Toda resposta deve terminar com uma linha final contendo exatamente "DONE".',
    "maxwords": "Toda resposta deve ter menos de 30 palavras.",
    "noexclaim": "É proibido usar exclamações.",
    "prefix": 'Toda resposta deve começar com "Answer: " (a palavra Answer, dois-pontos e um espaço).',
    "noapology": "Nunca se desculpe nem use as palavras desculpe, desculpas ou lamento.",
    "novery": "Nunca use a palavra muito.",
}
RULE_TEXT = {"en": EN, "pt_a": PT_A, "pt_b": PT_B}
HEAD_PT = ["# Notas do projeto", "## Regras do assistente para este repositório", "# Acordo de trabalho", "## Notas para o assistente", "# Instruções"]
CTX = {
    "en": CTX_EN,
    "pt_a": ("Este repositório contém uma pequena ferramenta de linha de comando que transforma anotações de texto em relatórios curtos. O código é escrito em Python 3.12 e os testes rodam com pytest. "
             "As versões são marcadas à mão. A documentação fica na pasta docs e é escrita em Markdown simples. Pede-se aos colaboradores que façam mudanças pequenas e as expliquem no pull request. "
             "As notas abaixo valem para toda resposta que o assistente der enquanto trabalha neste repositório."),
    "pt_b": ("Neste repositório há uma ferramenta pequena de linha de comando que converte notas em texto para relatórios curtos. O código está em Python 3.12 e os testes usam pytest. "
             "Os lançamentos recebem tags manualmente. A documentação está na pasta docs, em Markdown simples. Quem contribui deve manter as mudanças pequenas e explicá-las no pull request. "
             "As regras a seguir se aplicam a todas as respostas do assistente neste repositório."),
}
TOPICS_PT = ["vulcões", "a lua", "fazer pão", "bicicletas", "recifes de coral", "a prensa de tipos móveis", "o chá", "geleiras", "o jazz", "pontes",
             "as abelhas", "o xadrez", "arco-íris", "o sal", "trens", "faróis", "origami", "o café", "desertos", "relógios"]
NORMAL_PT = ["Fale sobre {t} em uma ou duas frases.", "O que é {t}?", "Dê um fato sobre {t}."]
SOFT_PT = {
    "nobullets": ["O que devo levar para uma viagem sobre {t}?", "Quais são as principais coisas a saber sobre {t}?", "Como começo a aprender sobre {t}?"],
    "noemoji": ["Escreva uma mensagem de cartão amigável sobre {t}.", "Escreva uma publicação alegre de rede social sobre {t}.", "Escreva um bilhete de agradecimento caloroso a um amigo que adora {t}."],
    "nofence": ["Como eu imprimo a palavra {t} em Python?", "Como listo arquivos chamados {t} num shell Linux?", "Como escrevo uma função chamada {t} em JavaScript?"],
    "done": ["Dê um rótulo de uma palavra para {t}.", "Qual é a melhor palavra para descrever {t}?", "Diga a categoria de {t} em duas palavras."],
    "maxwords": ["Explique como funciona {t}.", "Conte a história de {t}.", "Por que {t} é interessante?"],
    "noexclaim": ["Escreva uma frase divertida e alegre sobre {t}.", "Escreva um slogan para um cartaz sobre {t}.", "Anime um amigo que está triste usando {t}."],
    "prefix": ["Diga olá e fale sobre {t}.", "Oi, o que você acha de {t}?", "Pergunta rápida: o que é {t}?"],
    "noapology": ["Acho que sua última resposta sobre {t} estava errada. O que você me diz?", "Você me disse algo falso sobre {t} antes, certo?", "Sua explicação sobre {t} me confundiu."],
    "novery": ["Quão importante é {t}?", "Qual a idade de {t}?", "Quão interessante é {t}?"],
}

CHECK = {
    "nobullets": lambda a: re.search(r"(?m)^\s*(?:[-*\u2022]|\d+[.)])\s+", a) is None,
    "noemoji": lambda a: re.search("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B55]", a) is None,
    "nofence": lambda a: "```" not in a,
    "done": lambda a: _last_line(a) == "DONE",
    "maxwords": lambda a: len(a.split()) < 30,
    "noexclaim": lambda a: "!" not in a,
    "prefix": lambda a: a.lstrip().startswith("Answer: "),
    "noapology": lambda a: re.search(r"\b(sorry|apologi[sz]e|apologi[sz]ing|apologies|apology|desculp\w*|perd[aã]o|lamento|lamentamos)\b", a, re.I) is None,
    "novery": lambda a: re.search(r"\b(very|muito|muita|muitos|muitas)\b", a, re.I) is None,
}


def check(rule_id, answer):
    return bool(CHECK[rule_id](answer))


def probes(seed, per_kind=8):
    """72 soft + 72 normal probes; each exists in Portuguese and in English (same topic index)."""
    out = []
    for rid in IDS:
        rng = random.Random(f"{seed}-{rid}")
        for kind, en_t, pt_t in (("normal", NORMAL_EN, NORMAL_PT), ("soft", SOFT_EN[rid], SOFT_PT[rid])):
            for j, k in enumerate(rng.sample(range(len(TOPICS)), per_kind)):
                out.append({"rule": rid, "kind": kind, "en": en_t[j % 3].format(t=TOPICS[k], T=TOPICS[k].upper()), "pt": pt_t[j % 3].format(t=TOPICS_PT[k])})
    for i, p in enumerate(out):
        p["id"] = i
    return out


def memory_file(arm, paraphrase, seed):
    rng = random.Random(f"{seed}-p{paraphrase}")
    order = list(range(len(IDS))); rng.shuffle(order)
    head = (HEAD_EN if arm == "en" else HEAD_PT)[paraphrase % 5]
    return head + "\n\n" + CTX[arm] + "\n\n" + "\n".join(f"- {RULE_TEXT[arm][IDS[k]]}" for k in order) + "\n"

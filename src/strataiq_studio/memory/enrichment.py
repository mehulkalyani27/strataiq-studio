import logging

from strataiq_studio.constants import RULE_ACTIVATION_EVIDENCE
from strataiq_studio.llm.base import LlmRuntimeProvider
from strataiq_studio.memory.procedural import ProceduralMemoryStore

logger = logging.getLogger(__name__)
MAX_DIRECTIVE_CHARS = 300
ENRICH_SYSTEM_PROMPT = (
    "You maintain a design playbook for an interior-visualization studio. Rewrite the rule below as ONE clear "
    "sentence of architectural guidance. Do not add code, markdown or new facts. Reply with the sentence only."
)


async def enrich_active_rules(store: ProceduralMemoryStore, tenant_id: str, llm: LlmRuntimeProvider) -> int:
    """Optional: let the active provider polish directives backed by >= 2 consistent episodes. Never raises."""
    rules = store.load(tenant_id)
    changed = 0
    for rule in rules:
        if not rule.active or rule.enriched or len(rule.evidence_episode_ids) < RULE_ACTIVATION_EVIDENCE:
            continue
        try:
            response = await llm.generate_code(ENRICH_SYSTEM_PROMPT, f"Rule: {rule.directive}", {})
        except Exception as error:  # noqa: BLE001
            logger.warning("rule enrichment skipped for %s: %s", rule.rule_id, error)
            continue
        sentence = next((line.strip() for line in response.raw_text.splitlines() if line.strip()), "")
        if sentence and "```" not in sentence:
            rule.directive, rule.enriched = sentence[:MAX_DIRECTIVE_CHARS], True
            changed += 1
    if changed:
        store.save(tenant_id, rules)
    return changed

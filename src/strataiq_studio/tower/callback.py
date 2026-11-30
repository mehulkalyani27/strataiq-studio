import logging

import httpx

from strataiq_studio.config import Settings
from strataiq_studio.tower.models import BuildingIngestJob, TemplateCompletion

logger = logging.getLogger(__name__)
CALLBACK_TIMEOUT_SECS = 10.0


async def post_completion(
    settings: Settings,
    job: BuildingIngestJob,
    completion: TemplateCompletion,
    transport: httpx.AsyncBaseTransport | None = None,
) -> bool:
    """Tell the backend a template finished (or failed). Never raises: a lost callback is retried by re-enqueueing."""
    url = f"{settings.backend_api_url.rstrip('/')}/api/v1/towers/{job.tower_id}/templates/{job.template_id}/complete"
    headers = {"x-tenant-id": job.tenant_id, "x-internal-token": settings.internal_api_token.get_secret_value()}
    try:
        async with httpx.AsyncClient(transport=transport, timeout=CALLBACK_TIMEOUT_SECS) as client:
            response = await client.post(url, json=completion.model_dump(mode="json"), headers=headers)
        response.raise_for_status()
    except httpx.HTTPError as error:
        logger.warning("completion callback for template %s failed: %s", job.template_id, error)
        return False
    return True

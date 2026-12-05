"""Environment-backed settings for the agent-facing HTTP service."""

import os
from dataclasses import dataclass
from typing import FrozenSet, Optional


@dataclass(frozen=True)
class ServiceSettings:
    """Security-sensitive settings loaded once when the service starts."""

    service_token: str
    allowed_endpoint_hosts: FrozenSet[str]
    service_revision: Optional[str] = None
    deployment_environment: Optional[str] = None
    job_db_path: Optional[str] = None

    @classmethod
    def from_environment(cls) -> 'ServiceSettings':
        """Build settings without exposing secret values in logs or responses."""

        hosts = {
            item.strip().lower()
            for item in os.getenv('EVALSCOPE_ALLOWED_ENDPOINT_HOSTS', '').split(',')
            if item.strip()
        }
        return cls(
            service_token=os.getenv('EVALSCOPE_SERVICE_TOKEN', ''),
            allowed_endpoint_hosts=frozenset(hosts),
            service_revision=os.getenv('EVALSCOPE_SERVICE_REVISION') or None,
            deployment_environment=os.getenv('EVALSCOPE_DEPLOYMENT_ENVIRONMENT') or None,
            job_db_path=os.getenv('EVALSCOPE_JOB_DB_PATH') or None,
        )

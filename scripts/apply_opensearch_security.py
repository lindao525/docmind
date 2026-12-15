"""Apply the project-owned coordinating-read role using host-only admin TLS keys."""

import ssl

import httpx2

from app.config import Settings
from scripts.build_evaluation_dataset import ROOT


def main():
    settings = Settings()
    certificates = ROOT / "data/opensearch/certs"
    context = ssl.create_default_context(cafile=settings.opensearch_ca_file)
    context.load_cert_chain(certificates / "admin.pem", certificates / "admin-key.pem")
    payloads = {
        "roles/docmind_multi_read": {
            "cluster_permissions": [
                "indices:data/read/mget",
                "indices:data/read/scroll",
                "indices:data/read/scroll/clear",
            ],
            "index_permissions": [],
            "tenant_permissions": [],
        },
        "rolesmapping/docmind_multi_read": {
            "backend_roles": ["docmind_backend"],
            "hosts": [],
            "users": ["docmind_service"],
        },
    }
    with httpx2.Client(verify=context, trust_env=False, timeout=30) as client:
        for path, body in payloads.items():
            response = client.put(
                settings.opensearch_url + "/_plugins/_security/api/" + path, json=body
            )
            assert response.status_code in (200, 201), (
                "Project security role application failed",
                response.status_code,
            )
    print("Project coordinating-read role applied; admin key stayed on host.")


if __name__ == "__main__":
    main()

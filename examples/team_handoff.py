"""Try a manually reviewed team handoff with `python examples/team_handoff.py`."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from waggle.abhi import load_abhi_document
from waggle.embeddings import EmbeddingModel
from waggle.graph import MemoryGraph
from waggle.models import NodeType

PROJECT = "field-reports"
PRIVATE_NOTE = "PRIVATE-INCIDENT-317"


def main() -> None:
    model = EmbeddingModel("deterministic")
    with TemporaryDirectory(prefix="waggle-team-handoff-") as directory:
        root = Path(directory)
        with MemoryGraph(root / "field.db", model, tenant_id="field-engineering") as field:
            private_turn = field.observe_conversation(
                user_message=f"Internal incident reference: {PRIVATE_NOTE}",
                assistant_response="Saved for Field Engineering.",
                project=PROJECT,
                session_id="private-incident",
            )
            assert private_turn.verbatim_stored
            selected = field.add_node(
                label="Offline submission queue",
                content="Queue field reports in SQLite so devices can save submissions while disconnected.",
                node_type=NodeType.DECISION,
                metadata={"source_url": "https://sqlite.org/whentouse.html"},
                project=PROJECT,
            ).node

        source_url = selected.metadata["source_url"]
        print(f"Field Engineering proposes sharing this decision with Support Engineering for {PROJECT}.")
        print(selected.label)
        print(selected.content)
        print(f"Supporting source: {source_url}")
        print("Publish this decision? [y/N] ", end="", flush=True)
        if sys.stdin.readline().strip().lower() not in {"y", "yes"}:
            print("Handoff cancelled.")
            return

        archive = root / "field-reports.abhi"
        # Export a clean publication store containing only the fields reviewed above.
        with MemoryGraph(root / "publication.db", model, tenant_id="field-engineering") as publication:
            publication.add_node(
                label=selected.label,
                content=selected.content,
                node_type=NodeType.DECISION,
                project=PROJECT,
                metadata={"source_url": source_url},
            )
            publication.export_abhi(output_path=archive, include_embeddings=False)

        package = load_abhi_document(archive)
        assert len(package["nodes"]) == 1 and package["transcripts"] == []
        assert PRIVATE_NOTE not in json.dumps(package)
        print("Verified field-reports.abhi contains one decision and no private incident or transcript.")

        with MemoryGraph(root / "support.db", model, tenant_id="support-engineering") as support:
            assert support.get_stats().total_nodes == 0
            support.import_abhi(input_path=archive)
            result = support.query(query="How do field devices queue submissions offline?", project=PROJECT)
            assert len(result.nodes) == 1
            recalled = result.nodes[0]
            assert recalled.tenant_id == "support-engineering"
            assert recalled.content == selected.content and recalled.metadata["source_url"] == source_url
            print(f"Support Engineering recalled: {recalled.content}")
            print(f"Supporting source: {recalled.metadata['source_url']}")


if __name__ == "__main__":
    main()

"""Published parameter schemas must flag credentials on the outer property."""

from roboflow_workflows.v2.blocks import create_catalogue


def test_secret_parameters_are_private():
    catalogue = create_catalogue()
    checked = set()
    for kind in catalogue.block_types:
        spec = catalogue.entry(kind).spec
        properties = spec.params_schema()["properties"]
        for field in spec.fields.values():
            for marker in (field.whole, field.leaves):
                if marker is not None and "secret" in marker.kind_names:
                    assert properties[field.schema_property]["private"] is True, (
                        kind,
                        field.name,
                    )
                    checked.add(field.name)
    assert "aws_secret_access_key" in checked

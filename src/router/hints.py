from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class RouteContextHints:
    has_tabular_input: bool = False
    has_text_input: bool = False
    has_vision_input: bool = False
    target_column: str | None = None
    label_column: str | None = None
    entity_column: str | None = None
    time_column: str | None = None

    def hinted_data_types(self) -> list[str]:
        data_types: list[str] = []
        if self.has_text_input:
            data_types.append("text_corpus")
        if self.has_vision_input:
            data_types.append("document_images")
        if self.has_tabular_input:
            if self.entity_column and self.time_column:
                data_types.append("panel_data")
            elif self.time_column:
                data_types.append("time_series")
            else:
                data_types.append("cross_sectional_tabular")
        return data_types

    def has_outcome_signal(self) -> bool:
        return bool(self.target_column or self.label_column)


def build_route_hints(
    *,
    tabular_input: str | None = None,
    text_input: str | None = None,
    vision_input: str | None = None,
    target_column: str | None = None,
    label_column: str | None = None,
    entity_column: str | None = None,
    time_column: str | None = None,
) -> RouteContextHints:
    return RouteContextHints(
        has_tabular_input=bool(tabular_input),
        has_text_input=bool(text_input),
        has_vision_input=bool(vision_input),
        target_column=target_column,
        label_column=label_column,
        entity_column=entity_column,
        time_column=time_column,
    )

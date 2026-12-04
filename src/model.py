from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class RelationalGraphConvLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_relations: int,
        dropout: float,
        use_edge_gating: bool = False,
        gate_bias_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_size, hidden_size)
        self.relation_linears = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_relations)])
        self.use_edge_gating = use_edge_gating
        if self.use_edge_gating:
            self.gate_linears = nn.ModuleList([nn.Linear(hidden_size * 2, 1) for _ in range(num_relations)])
            for gate_linear in self.gate_linears:
                nn.init.constant_(gate_linear.bias, gate_bias_init)
        else:
            self.gate_linears = None
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        out = self.self_linear(x)

        if edge_index.numel() > 0:
            src, dst = edge_index
            aggregated = torch.zeros_like(out)
            degree = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)

            for relation_id, relation_linear in enumerate(self.relation_linears):
                mask = edge_type == relation_id
                if mask.sum() == 0:
                    continue
                rel_src = src[mask]
                rel_dst = dst[mask]
                messages = relation_linear(x[rel_src])
                if self.use_edge_gating:
                    assert self.gate_linears is not None
                    gate_input = torch.cat([x[rel_src], x[rel_dst]], dim=-1)
                    gates = torch.sigmoid(self.gate_linears[relation_id](gate_input))
                    messages = messages * gates
                aggregated.index_add_(0, rel_dst, messages)
                degree.index_add_(0, rel_dst, torch.ones_like(rel_dst, dtype=x.dtype))

            degree = degree.clamp_min(1.0).unsqueeze(-1)
            out = out + aggregated / degree

        out = self.layer_norm(out)
        out = F.relu(out)
        return self.dropout(out)


class GraphEncoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_relations: int,
        num_layers: int,
        dropout: float,
        num_node_types: int,
        num_pos_tags: int,
        num_fgpos_tags: int,
        use_target_pos_features: bool,
        use_gated_rgcn: bool = False,
        rgcn_gate_bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.node_type_embedding = nn.Embedding(num_node_types, hidden_size)
        self.use_target_pos_features = use_target_pos_features
        if self.use_target_pos_features:
            self.pos_embedding = nn.Embedding(num_pos_tags, hidden_size)
            self.fgpos_embedding = nn.Embedding(num_fgpos_tags, hidden_size)
        self.layers = nn.ModuleList(
            [
                RelationalGraphConvLayer(
                    hidden_size,
                    num_relations,
                    dropout,
                    use_edge_gating=use_gated_rgcn,
                    gate_bias_init=rgcn_gate_bias,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        node_embeddings: torch.Tensor,
        node_type_ids: torch.Tensor,
        target_pos_ids: torch.Tensor,
        target_fgpos_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        target_node_indices: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_projection(node_embeddings) + self.node_type_embedding(node_type_ids)
        if self.use_target_pos_features:
            x[target_node_indices] = (
                x[target_node_indices]
                + self.pos_embedding(target_pos_ids)
                + self.fgpos_embedding(target_fgpos_ids)
            )
        for layer in self.layers:
            x = layer(x, edge_index, edge_type)
        return x[target_node_indices]


class THMNModel(nn.Module):
    def __init__(
        self,
        text_encoder: Any,
        hidden_size: int,
        graph_hidden_size: int,
        num_relations: int,
        graph_num_layers: int,
        dropout: float,
        use_graph_branch: bool = True,
        use_contextual_graph_nodes: bool = False,
        num_node_types: int = 3,
        num_pos_tags: int = 1,
        num_fgpos_tags: int = 1,
        use_target_pos_features: bool = False,
        use_wordnet_basic_meaning_contrast: bool = False,
        use_global_sentence_repr: bool = False,
        use_gated_rgcn: bool = False,
        rgcn_gate_bias: float = 1.0,
        num_labels: int = 2,
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.text_hidden_size = hidden_size
        self.use_graph_branch = use_graph_branch
        self.use_contextual_graph_nodes = use_contextual_graph_nodes
        self.use_target_pos_features = use_target_pos_features
        self.use_wordnet_basic_meaning_contrast = use_wordnet_basic_meaning_contrast
        self.use_global_sentence_repr = use_global_sentence_repr
        if self.use_global_sentence_repr:
            self.global_context_projection = nn.Sequential(
                nn.Linear(hidden_size * 4, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.global_context_projection = None
        if self.use_graph_branch:
            self.graph_encoder = GraphEncoder(
                input_size=hidden_size,
                hidden_size=graph_hidden_size,
                num_relations=num_relations,
                num_layers=graph_num_layers,
                dropout=dropout,
                num_node_types=num_node_types,
                num_pos_tags=num_pos_tags,
                num_fgpos_tags=num_fgpos_tags,
                use_target_pos_features=use_target_pos_features,
                use_gated_rgcn=use_gated_rgcn,
                rgcn_gate_bias=rgcn_gate_bias,
            )
            classifier_input_size = hidden_size + graph_hidden_size
        else:
            self.graph_encoder = None
            classifier_input_size = hidden_size
        if self.use_wordnet_basic_meaning_contrast:
            self.wordnet_contrast_projection = nn.Sequential(
                nn.Linear(hidden_size * 4, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            classifier_input_size += hidden_size
        else:
            self.wordnet_contrast_projection = None
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def mean_pool(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = mask.unsqueeze(-1).float()
        masked_hidden = hidden_states * mask
        pooled = masked_hidden.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return pooled

    def encode_target_text(
        self,
        hidden_states: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.mean_pool(hidden_states, target_mask)

    def encode_graph_nodes(
        self,
        node_input_ids: torch.Tensor,
        node_attention_mask: torch.Tensor,
        sentence_hidden_states: torch.Tensor | None = None,
        node_context_masks: torch.Tensor | None = None,
        node_sample_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_embeddings = self.text_encoder.get_input_embeddings()(node_input_ids)
        node_attention_mask = node_attention_mask.unsqueeze(-1).float()
        static_pooled = (input_embeddings * node_attention_mask).sum(dim=1) / node_attention_mask.sum(dim=1).clamp_min(1.0)

        if sentence_hidden_states is None or node_context_masks is None or node_sample_indices is None:
            return static_pooled

        contextual_hidden = sentence_hidden_states[node_sample_indices]
        node_context_masks = node_context_masks.unsqueeze(-1)
        contextual_pooled = (contextual_hidden * node_context_masks).sum(dim=1) / node_context_masks.sum(dim=1).clamp_min(1.0)
        has_context = node_context_masks.sum(dim=1) > 0
        return torch.where(has_context, contextual_pooled, static_pooled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_mask: torch.Tensor,
        target_pos_ids: torch.Tensor,
        target_fgpos_ids: torch.Tensor,
        node_input_ids: torch.Tensor,
        node_attention_mask: torch.Tensor,
        node_type_ids: torch.Tensor,
        node_context_masks: torch.Tensor,
        node_sample_indices: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        target_node_indices: torch.Tensor,
        wordnet_input_ids: torch.Tensor,
        wordnet_attention_mask: torch.Tensor,
        wordnet_available_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        class_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        target_repr = self.encode_target_text(hidden_states, target_mask)
        if self.use_global_sentence_repr:
            sentence_repr = self.mean_pool(hidden_states, attention_mask)
            global_context_input = torch.cat(
                [
                    target_repr,
                    sentence_repr,
                    torch.abs(target_repr - sentence_repr),
                    target_repr * sentence_repr,
                ],
                dim=-1,
            )
            assert self.global_context_projection is not None
            text_repr = self.global_context_projection(global_context_input)
        else:
            text_repr = target_repr
        if self.use_graph_branch:
            node_repr = self.encode_graph_nodes(
                node_input_ids,
                node_attention_mask,
                sentence_hidden_states=hidden_states if self.use_contextual_graph_nodes else None,
                node_context_masks=node_context_masks if self.use_contextual_graph_nodes else None,
                node_sample_indices=node_sample_indices if self.use_contextual_graph_nodes else None,
            )
            graph_repr = self.graph_encoder(
                node_repr,
                node_type_ids,
                target_pos_ids,
                target_fgpos_ids,
                edge_index,
                edge_type,
                target_node_indices,
            )
            fused_parts = [text_repr, graph_repr]
        else:
            fused_parts = [text_repr]

        if self.use_wordnet_basic_meaning_contrast:
            meaning_outputs = self.text_encoder(input_ids=wordnet_input_ids, attention_mask=wordnet_attention_mask)
            meaning_repr = self.mean_pool(meaning_outputs.last_hidden_state, wordnet_attention_mask)
            available_mask = wordnet_available_mask.unsqueeze(-1).float()
            meaning_repr = meaning_repr * available_mask
            contrast_input = torch.cat(
                [
                    target_repr,
                    meaning_repr,
                    torch.abs(target_repr - meaning_repr),
                    target_repr * meaning_repr,
                ],
                dim=-1,
            )
            assert self.wordnet_contrast_projection is not None
            contrast_repr = self.wordnet_contrast_projection(contrast_input) * available_mask
            fused_parts.append(contrast_repr)

        fused_repr = self.dropout(torch.cat(fused_parts, dim=-1))
        logits = self.classifier(fused_repr)

        outputs = {"logits": logits}
        if labels is not None:
            outputs["loss"] = F.cross_entropy(logits, labels, weight=class_weights)
        return outputs

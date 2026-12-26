import datetime
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..datastructures.enums import (
    NodeType, EdgeType, TransactionType
)
from ..datastructures.attributes import (
    TransactionAttributes, NodeAttributes
)
from ..utils.currency_conversion import (
    convert_currency, generate_structured_amounts as generate_structured_amounts_util
)

from ..utils.random_instance import random_instance
from typing import Any

logger = logging.getLogger(__name__)

try:
    from forex_python.converter import CurrencyRates
except ImportError:
    logger.warning("forex-python not available. Currency conversion will be disabled.")
    CurrencyRates = None


def deduplicate_preserving_order(items: list[str]) -> list[str]:
    """Remove duplicates while preserving order deterministically"""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


@dataclass
class EntitySelection:
    """Represents a selection of entities for a pattern"""
    central_entities: list[str]  # Main actors (the individual, front business)
    # Supporting entities (overseas accounts, multiple accounts)
    peripheral_entities: list[str]


@dataclass
class TransactionSequence:
    """Represents a sequence of transactions with timing"""
    transactions: list[tuple[str, str, TransactionAttributes]
                       ]
    sequence_name: str
    start_time: datetime.datetime
    duration: datetime.timedelta


class PatternInjector:
    """Base pattern injector with common functionality"""

    def __init__(self, graph_generator, params: dict[str, Any]):
        self.graph = graph_generator.graph
        self.graph_generator = graph_generator
        self.params = params
        self.time_span = params.get("time_span", {})

    @property
    @abstractmethod
    def num_required_entities(self) -> int:
        """Minimum number of entities required for this pattern."""
        pass

    def _create_transaction_edge(self,
                                 src_id: str,
                                 dest_id: str,
                                 timestamp: datetime.datetime,
                                 amount: float,
                                 transaction_type: TransactionType = TransactionType.TRANSFER,
                                 is_fraudulent: bool = True) -> TransactionAttributes:
        """Helper to create transaction attributes.

        `amount` is in the reporting currency, as all amounts in the configuration;
        the transaction gets the equivalent in the currency of the account.
        """
        # Prefer currency of the source account; fall back to destination or EUR
        currency = "EUR"
        if self.graph.has_node(src_id):
            currency = self.graph.nodes[src_id].get("currency", currency)
        elif self.graph.has_node(dest_id):
            currency = self.graph.nodes[dest_id].get("currency", currency)

        reporting_currency = self.params.get("reporting_currency", "USD")
        amount = round(convert_currency(
            amount, reporting_currency, currency), 2)

        # Compute time since previous transaction for this entity
        time_since_previous = None
        if hasattr(self.graph_generator, 'entity_transaction_history'):
            last_tx_time = self.graph_generator.entity_transaction_history.get(
                src_id)
            if last_tx_time is not None:
                time_since_previous = timestamp - last_tx_time

            # Update the history
            self.graph_generator.entity_transaction_history[src_id] = timestamp

        return TransactionAttributes(
            timestamp=timestamp,
            amount=amount,
            currency=currency,
            transaction_type=transaction_type,
            is_fraudulent=is_fraudulent,
            time_since_previous_transaction=time_since_previous
        )


class StructuralComponent(ABC):
    """Base class for structural components of patterns"""

    def __init__(self, graph_generator, params: dict[str, Any]):
        self.graph = graph_generator.graph
        self.graph_generator = graph_generator
        self.params = params

    @property
    @abstractmethod
    def num_required_entities(self) -> int:
        """Minimum number of entities this structural component needs."""
        pass

    @abstractmethod
    def select_entities(self, available_entities: list[str]) -> EntitySelection:
        """Select entities based on structural requirements"""
        pass

    def filter_entities_by_criteria(self, entities: list[str], criteria: dict[str, Any]) -> list[str]:
        """Helper to filter entities based on various criteria"""
        filtered = []
        for entity_id in entities:
            attrs = self.graph.nodes[entity_id]

            # Check node type
            if criteria.get("node_type") and attrs.get("node_type") != criteria["node_type"]:
                continue

            # Check high-risk geography
            if criteria.get("high_risk_geography"):
                address = attrs.get("address", {})
                if address.get("country") not in self.params.get("high_risk_countries", []):
                    continue

            # Check business category risk
            if criteria.get("high_risk_business"):
                if not attrs.get("is_high_risk_category", False):
                    continue

            # Check if entity has multiple accounts (optimized)
            if criteria.get("multiple_accounts"):
                min_accounts = criteria.get("min_accounts", 2)
                owned_accounts = self._get_owned_accounts(entity_id)
                if len(owned_accounts) < min_accounts:
                    continue

            # Check for overseas connections
            if criteria.get("overseas_connections"):
                entity_country = attrs.get("address", {}).get("country")
                if not self._has_overseas_connections(entity_id, entity_country):
                    continue

            filtered.append(entity_id)

        return filtered

    def _get_owned_accounts(self, entity_id: str) -> list[str]:
        """Efficiently get all accounts owned by an entity (individual or business)"""
        owned_accounts = []

        # Direct accounts - sort neighbors to ensure deterministic order
        for neighbor_id in sorted(self.graph.neighbors(entity_id)):
            if self.graph.nodes[neighbor_id].get("node_type") == NodeType.ACCOUNT:
                owned_accounts.append(neighbor_id)

        # If entity is an individual, also check business accounts they own
        if self.graph.nodes[entity_id].get("node_type") == NodeType.INDIVIDUAL:
            for neighbor_id in sorted(self.graph.neighbors(entity_id)):
                if self.graph.nodes[neighbor_id].get("node_type") == NodeType.BUSINESS:
                    # Get accounts of owned businesses
                    for business_neighbor in sorted(self.graph.neighbors(neighbor_id)):
                        if self.graph.nodes[business_neighbor].get("node_type") == NodeType.ACCOUNT:
                            owned_accounts.append(business_neighbor)

        # Use deduplicate_preserving_order instead of set to maintain deterministic order
        return deduplicate_preserving_order(owned_accounts)

    def _has_overseas_connections(self, entity_id: str, entity_country: str) -> bool:
        """Check if entity has connections to different countries"""
        if not entity_country:
            return False

        for neighbor_id in self.graph.neighbors(entity_id):
            neighbor_country = self.graph.nodes[neighbor_id].get(
                "address", {}).get("country")
            if neighbor_country and neighbor_country != entity_country:
                return True
        return False

    # ------------------------------------------------------------------
    #  Convenience for fast entity retrieval
    # ------------------------------------------------------------------
    def get_cluster(self, name: str) -> list[str]:
        """Return pre-computed entity cluster from the parent graph generator (if available)."""
        if hasattr(self.graph_generator, "entity_clusters"):
            return self.graph_generator.entity_clusters.get(name, [])
        return []

    def get_combined_clusters(self, cluster_names: list[str], deduplicate: bool = True) -> list[str]:
        """Get entities from multiple clusters combined."""
        combined = []
        for cluster_name in cluster_names:
            combined.extend(self.get_cluster(cluster_name))

        if deduplicate:
            return deduplicate_preserving_order(combined)
        return combined

    def get_high_risk_entities(self, include_super_high_risk: bool = True) -> list[str]:
        """Get all high-risk entities across different risk factors."""
        clusters_to_combine = [
            "high_risk_countries",
            "high_risk_business_categories",
            "high_risk_age_groups",
            "high_risk_occupations",
            "high_risk_score"
        ]

        if include_super_high_risk:
            clusters_to_combine.append("super_high_risk")

        return self.get_combined_clusters(clusters_to_combine, deduplicate=True)

    def get_high_risk_individuals(self, cluster_names: list[str] = None, max_entities: int = None) -> list[str]:
        """Efficiently get high-risk individuals from specified clusters.

        Args:
            cluster_names: list of cluster names to search. Defaults to common high-risk clusters.
            max_entities: Maximum number of entities to return (for performance)

        Returns:
            list of individual entity IDs, prioritized by risk level
        """
        if cluster_names is None:
            cluster_names = ["structuring_candidates",
                             "intermediaries", "super_high_risk", "high_risk_score"]

        potential_individuals = []
        for cluster_name in cluster_names:
            # Get entities from existing clusters and filter to individuals
            cluster_entities = self.get_cluster(cluster_name)
            cluster_individuals = [e for e in cluster_entities
                                   if self.graph.nodes[e].get("node_type") == NodeType.INDIVIDUAL]
            potential_individuals.extend(cluster_individuals)

            # Early stopping for performance
            if max_entities and len(potential_individuals) > max_entities:
                break

        # Remove duplicates while preserving priority order
        return list(dict.fromkeys(potential_individuals))

    def get_entities_with_multiple_risk_factors(self) -> list[str]:
        """Get entities that appear in multiple risk clusters (indicating compound risk)."""
        risk_clusters = [
            "high_risk_countries",
            "high_risk_business_categories",
            "high_risk_age_groups",
            "high_risk_occupations",
            "high_risk_score"
        ]

        entity_risk_count = {}
        for cluster_name in risk_clusters:
            for entity_id in self.get_cluster(cluster_name):
                entity_risk_count[entity_id] = entity_risk_count.get(
                    entity_id, 0) + 1

        # Return entities with 2+ risk factors (sorted for determinism)
        return sorted([entity_id for entity_id, count in entity_risk_count.items() if count >= 2])

    def prioritize_by_risk_factors(self, entities: list[str]) -> list[str]:
        """Sort entities by number of risk factors (highest risk first)."""
        risk_clusters = [
            "high_risk_countries",
            "high_risk_business_categories",
            "high_risk_age_groups",
            "high_risk_occupations",
            "high_risk_score"
        ]

        entity_risk_count = {}
        for entity_id in entities:
            count = 0
            for cluster_name in risk_clusters:
                if entity_id in self.get_cluster(cluster_name):
                    count += 1
            entity_risk_count[entity_id] = count

        # Sort by risk count (descending), then by entity_id for stability
        return sorted(entities, key=lambda x: (-entity_risk_count.get(x, 0), x))

    def get_mixed_risk_entities(
        self,
        high_risk_clusters: list[str],
        fallback_pool: list[str],
        num_needed: int,
        high_risk_ratio: float = None,
        node_type_filter: NodeType = None
    ) -> list[str]:
        """
        Get a mix of high-risk and general population entities.


        Args:
            high_risk_clusters: Cluster names to draw high-risk entities from
            fallback_pool: General pool of entities (e.g., all individuals)
            num_needed: Total number of entities to return
            high_risk_ratio: Fraction from high-risk clusters. If None, reads from
                fraud_selection_config.high_risk_ratio in graph config (default 0.40).
            node_type_filter: Optional filter for entity type (INDIVIDUAL, BUSINESS)

        Returns:
            Mixed list of entities with realistic risk distribution
        """
        from ..utils.random_instance import random_instance

        # Read default from graph config if not explicitly passed
        if high_risk_ratio is None:
            high_risk_ratio = self.graph_generator.params.get(
                'fraud_selection_config', {}).get('high_risk_ratio', 0.40)

        # Get high-risk entities from pre-computed clusters (efficient!)
        high_risk_entities = self.get_combined_clusters(high_risk_clusters)

        # Filter by node type if specified (using pre-computed all_nodes for efficiency)
        if node_type_filter:
            # Use pre-computed all_nodes instead of iterating graph
            if hasattr(self.graph_generator, 'all_nodes'):
                type_entities_set = set(
                    self.graph_generator.all_nodes.get(node_type_filter, []))
                high_risk_entities = [
                    e for e in high_risk_entities if e in type_entities_set]
                fallback_pool = [
                    e for e in fallback_pool if e in type_entities_set]
            else:
                # Fallback to graph iteration only if all_nodes not available
                high_risk_entities = [
                    e for e in high_risk_entities
                    if self.graph.nodes[e].get("node_type") == node_type_filter
                ]
                fallback_pool = [
                    e for e in fallback_pool
                    if self.graph.nodes[e].get("node_type") == node_type_filter
                ]

        # Remove duplicates
        high_risk_entities = deduplicate_preserving_order(high_risk_entities)
        fallback_pool = deduplicate_preserving_order(fallback_pool)

        # Calculate how many from each pool
        num_high_risk = int(num_needed * high_risk_ratio)
        num_general = num_needed - num_high_risk

        # Sample from high-risk (or all if not enough)
        if len(high_risk_entities) >= num_high_risk:
            selected_high_risk = random_instance.sample(
                high_risk_entities, num_high_risk)
        else:
            selected_high_risk = high_risk_entities.copy()
            num_general += (num_high_risk - len(high_risk_entities))

        # Sample from general pool (excluding already selected)
        # Use set for O(1) lookup instead of list iteration
        selected_high_risk_set = set(selected_high_risk)
        general_pool = [
            e for e in fallback_pool if e not in selected_high_risk_set]
        if len(general_pool) >= num_general:
            selected_general = random_instance.sample(
                general_pool, num_general)
        else:
            selected_general = general_pool.copy()

        # Combine and shuffle
        result = selected_high_risk + selected_general
        random_instance.shuffle(result)
        return result


class TemporalComponent(ABC):
    """Base class for temporal components of patterns"""

    def __init__(self, graph_generator, params: dict[str, Any]):
        self.graph = graph_generator.graph
        self.graph_generator = graph_generator
        self.params = params
        self.time_span = params.get("time_span", {})

    @abstractmethod
    def generate_transaction_sequences(self, entity_selection: EntitySelection) -> list[TransactionSequence]:
        """Generate transaction sequences based on temporal pattern"""
        pass

    def _get_owned_accounts(self, entity_id: str) -> list[str]:
        """Get all accounts owned by an entity (individual or business)"""
        owned_accounts = []

        # Direct accounts - sort neighbors to ensure deterministic order
        for neighbor_id in sorted(self.graph.neighbors(entity_id)):
            if self.graph.nodes[neighbor_id].get("node_type") == NodeType.ACCOUNT:
                owned_accounts.append(neighbor_id)

        # If entity is an individual, also check business accounts they own
        if self.graph.nodes[entity_id].get("node_type") == NodeType.INDIVIDUAL:
            for neighbor_id in sorted(self.graph.neighbors(entity_id)):
                if self.graph.nodes[neighbor_id].get("node_type") == NodeType.BUSINESS:
                    # Get accounts of owned businesses
                    for business_neighbor in sorted(self.graph.neighbors(neighbor_id)):
                        if self.graph.nodes[business_neighbor].get("node_type") == NodeType.ACCOUNT:
                            owned_accounts.append(business_neighbor)

        # Remove duplicates deterministically
        return deduplicate_preserving_order(owned_accounts)

    def generate_timestamps(self,
                            start_time: datetime.datetime,
                            pattern_type: str,
                            count: int) -> list[datetime.datetime]:
        """Generate timestamps based on different temporal patterns"""

        if pattern_type == "high_frequency":
            # Burst of transactions in short time window
            timestamps = []
            for i in range(count):
                offset_minutes = random_instance.randint(
                    0, 1440)  # Within 24 hours
                timestamps.append(
                    start_time + datetime.timedelta(minutes=offset_minutes))
            return sorted(timestamps)

        elif pattern_type == "synchronized":
            # The temporal component using this will handle synchronization across entities.
            timestamps = []
            for i in range(count):
                offset_minutes = random_instance.randint(
                    0, 1440)  # Within 24 hours
                timestamps.append(
                    start_time + datetime.timedelta(minutes=offset_minutes))
            return sorted(timestamps)

        elif pattern_type == "periodic":
            # Regular intervals over longer period
            timestamps = []
            current_time = start_time
            for i in range(count):
                timestamps.append(current_time)
                days_offset = random_instance.choice(
                    [7, 14, 30])  # Weekly/monthly
                current_time += datetime.timedelta(days=days_offset)
            return timestamps

        elif pattern_type == "immediate_followup":
            # Quick sequence after initial trigger
            timestamps = []
            for i in range(count):
                offset_minutes = random_instance.randint(
                    0, 30)  # Within 30 minutes
                timestamps.append(
                    start_time + datetime.timedelta(minutes=offset_minutes))
            return sorted(timestamps)

        else:
            # Random spread
            timestamps = []
            for i in range(count):
                offset_hours = random_instance.randint(0, 168)  # Within a week
                timestamps.append(
                    start_time + datetime.timedelta(hours=offset_hours))
            return sorted(timestamps)

    def convert_currency(self, amount: float, from_currency: str, to_currency: str,
                         transaction_date: datetime.datetime = None) -> float:
        """Convert amount from one currency to another using the utility module.

        Args:
            amount: Amount to convert
            from_currency: Source currency code (e.g., 'EUR', 'GBP')
            to_currency: Target currency code (e.g., 'USD')
            transaction_date: Date for historical rates (unused - using current rates)

        Returns:
            Converted amount in target currency
        """
        return convert_currency(amount, from_currency, to_currency)

    def generate_structured_amounts(self, count: int, base_amount: float = None,
                                    target_currency: str = None,
                                    transaction_date: datetime.datetime = None) -> list[float]:
        """Generate amounts that may be structured to avoid thresholds"""

        # Get reporting threshold and currency from config
        reporting_threshold = self.params.get("reporting_threshold", 10000)
        reporting_currency = self.params.get("reporting_currency", "USD")

        # Use the utility function for structured amount generation
        return generate_structured_amounts_util(
            count=count,
            reporting_threshold=reporting_threshold,
            reporting_currency=reporting_currency,
            target_currency=target_currency,
            base_amount=base_amount
        )

    def generate_layering_transactions(
        self,
        source_account: str,
        dest_account: str,
        amount: float,
        start_time: datetime.datetime,
        pattern_injector: 'PatternInjector',
        exclude_accounts: list[str] = None
    ) -> tuple[list[tuple[str, str, TransactionAttributes]], datetime.datetime, float]:
        """
        Generate intermediate layering transactions between source and destination.

        This adds extra hops to make fraud patterns harder to detect with shallow models.
        The layering hops use legitimate-looking amounts and timing.

        Args:
            source_account: Starting account ID
            dest_account: Final destination account ID
            amount: Amount to transfer through the chain
            start_time: Starting timestamp for the chain
            pattern_injector: PatternInjector instance for creating edges
            exclude_accounts: Accounts to exclude from intermediate selection

        Returns:
            tuple of (transactions_list, final_timestamp, remaining_amount)
        """
        layering_config = self.params.get("layering_config", {})

        # Check if layering is enabled
        if not layering_config.get("enabled", False):
            return [], start_time, amount

        min_hops = layering_config.get("min_extra_hops", 2)
        max_hops = layering_config.get("max_extra_hops", 5)
        hop_delay_hours = layering_config.get("hop_delay_hours", [1, 48])
        amount_decay_range = layering_config.get(
            "amount_decay_range", [0.95, 0.99])

        # Determine number of layering hops
        num_hops = random_instance.randint(min_hops, max_hops)

        if num_hops == 0:
            return [], start_time, amount

        # Build exclusion set
        exclude_set = set(exclude_accounts or [])
        exclude_set.add(source_account)
        exclude_set.add(dest_account)

        # Get pool of potential intermediate accounts
        use_clustered = layering_config.get(
            "use_clustered_intermediaries", False)

        if use_clustered:
            # Use accounts owned by high-risk entities as intermediaries.
            # This concentrates layering hops at the same nodes across patterns,
            # increasing edge-label homophily.
            if not hasattr(self.graph_generator, '_clustered_intermediary_pool'):
                entity_clusters = getattr(
                    self.graph_generator, 'entity_clusters', {})
                high_risk_entities = set()
                for cluster_name in [
                    "high_risk_score", "super_high_risk",
                    "high_risk_countries", "high_risk_business_categories",
                    "high_risk_occupations"
                ]:
                    high_risk_entities.update(
                        entity_clusters.get(cluster_name, []))
                # Collect their accounts
                hr_accounts = []
                for entity_id in high_risk_entities:
                    hr_accounts.extend(self._get_owned_accounts(entity_id))
                self.graph_generator._clustered_intermediary_pool = list(
                    set(hr_accounts))
            intermediate_pool = [
                acc for acc in
                self.graph_generator._clustered_intermediary_pool
                if acc not in exclude_set]
        else:
            all_accounts = list(
                self.graph_generator.all_nodes.get(NodeType.ACCOUNT, []))
            intermediate_pool = [
                acc for acc in all_accounts if acc not in exclude_set]

        if len(intermediate_pool) < num_hops:
            # Not enough accounts for layering, skip
            return [], start_time, amount

        # Select random intermediate accounts
        intermediate_accounts = random_instance.sample(
            intermediate_pool, num_hops)

        # Build the chain: source -> inter1 -> inter2 -> ... -> (returns before dest)
        chain = [source_account] + intermediate_accounts

        transactions = []
        current_time = start_time
        current_amount = amount

        # Get legitimate amount range for transfers (from background patterns)
        background_cfg = self.params.get("backgroundPatterns", {})
        random_payments_cfg = background_cfg.get("randomPayments", {})
        amount_ranges = random_payments_cfg.get("amount_ranges", {})
        transfer_range = amount_ranges.get("transfer", [5.0, 800.0])

        for i in range(len(chain) - 1):
            src = chain[i]
            dest = chain[i + 1]

            # Apply amount decay (simulating fees/splits)
            decay = random_instance.uniform(
                amount_decay_range[0], amount_decay_range[1])
            current_amount *= decay

            # If using legit amounts, blend with legitimate transfer range
            # But keep the overall amount proportional to maintain flow balance
            use_legit = layering_config.get("use_legit_amounts", True)
            if use_legit and current_amount > transfer_range[1]:
                # For large amounts, just apply decay (realistic for layering)
                tx_amount = round(current_amount, 2)
            else:
                tx_amount = round(current_amount, 2)

            # Create transaction
            tx_attrs = pattern_injector._create_transaction_edge(
                src_id=src,
                dest_id=dest,
                timestamp=current_time,
                amount=tx_amount,
                transaction_type=TransactionType.TRANSFER,
                is_fraudulent=True  # These are fraudulent layering hops
            )

            transactions.append((src, dest, tx_attrs))

            # Add delay before next hop
            delay_hours = random_instance.uniform(
                hop_delay_hours[0], hop_delay_hours[1])
            current_time += datetime.timedelta(hours=delay_hours)

        # Return the transactions, final time, and remaining amount
        # The caller should continue from the last intermediate to dest_account
        return transactions, current_time, current_amount


class CompositePattern(PatternInjector):
    """Base class for patterns composed of structural and temporal components"""

    def __init__(self,
                 structural_component: StructuralComponent,
                 temporal_component: TemporalComponent,
                 graph_generator,
                 params: dict[str, Any]):
        super().__init__(graph_generator, params)
        self.structural = structural_component
        self.temporal = temporal_component

    @property
    def num_required_entities(self) -> int:
        """Number of entities required, delegated to the structural component."""
        return self.structural.num_required_entities

    def inject_pattern(self, entities: list[str]) -> list[tuple[str, str, TransactionAttributes]]:
        """Generate all edges for this pattern without mutating the master graph.
        The caller (GraphGenerator) decides when to merge the resulting sub-graph."""

        generated_edges: list[tuple[str, str, TransactionAttributes]] = []

        try:
            # Entity selection
            entity_selection = self.structural.select_entities(entities)
            if not entity_selection.central_entities:
                return generated_edges

            # Build sequences
            for sequence in self.temporal.generate_transaction_sequences(entity_selection):
                generated_edges.extend(sequence.transactions)

        except Exception as e:
            logger.error("Failed to build pattern %s: %s", self.__class__.__name__, e)

        return generated_edges

    def inject_pattern_generator(self, entities: list[str]):
        """Generate all edges for this pattern as a generator."""
        try:
            # Entity selection
            entity_selection = self.structural.select_entities(entities)
            if not entity_selection.central_entities:
                return

            # Yield transactions from each sequence
            for sequence in self.temporal.generate_transaction_sequences(entity_selection):
                yield from sequence.transactions

        except Exception as e:
            logger.error("Failed to build pattern %s: %s", self.__class__.__name__, e)

    @property
    def pattern_name(self) -> str:
        """Return a descriptive name for this pattern"""
        return f"{self.structural.__class__.__name__}_{self.temporal.__class__.__name__}"

    def set_tx_budget(self, n):
        """set an optional upper bound for number of transactions this pattern
        may generate.  Temporal component implementations should respect
        `self.tx_budget` if it is not None."""
        try:
            n_int = None if n is None else int(max(0, n))
        except Exception:
            n_int = None
        # Store on both the wrapper and the temporal component for convenience
        setattr(self, "tx_budget", n_int)
        if hasattr(self.temporal, "__dict__"):
            setattr(self.temporal, "tx_budget", n_int)

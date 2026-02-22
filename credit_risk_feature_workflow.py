from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence


@dataclass
class ColumnSpec:
    """Represents an input table column."""

    name: str
    dtype: str
    nullable: bool = True


@dataclass
class FeatureSpec:
    """Represents a generated feature with a PySpark SQL expression."""

    name: str
    dtype: str
    expression: str
    nullable: bool = True
    description: str = ""


@dataclass
class WorkflowInput:
    """Inputs required by the multi-agent feature engineering workflow."""

    source_table: str
    output_table: str
    primary_key: str
    columns: Sequence[ColumnSpec]
    cache_level: str = "MEMORY_AND_DISK"


@dataclass
class ValidationIssue:
    level: str
    message: str


@dataclass
class WorkflowResult:
    feature_schema: List[FeatureSpec]
    issues: List[ValidationIssue]
    pyspark_code: str


class FeatureSchemaAgent:
    """Agent 1: creates baseline credit-risk feature schema."""

    def build_feature_schema(self, workflow_input: WorkflowInput) -> List[FeatureSpec]:
        available = {col.name for col in workflow_input.columns}

        features = [
            FeatureSpec(
                name="debt_to_income_ratio",
                dtype="double",
                expression="CASE WHEN annual_income > 0 THEN total_debt / annual_income ELSE NULL END",
                nullable=True,
                description="Debt burden relative to annual income.",
            ),
            FeatureSpec(
                name="credit_utilization_ratio",
                dtype="double",
                expression="CASE WHEN credit_limit > 0 THEN revolving_balance / credit_limit ELSE NULL END",
                nullable=True,
                description="Revolving utilization of total credit line.",
            ),
            FeatureSpec(
                name="delinquency_intensity_12m",
                dtype="double",
                expression="coalesce(delinquency_count_12m, 0) / 12.0",
                nullable=False,
                description="Average monthly delinquency frequency.",
            ),
            FeatureSpec(
                name="risk_flag_high_utilization",
                dtype="int",
                expression="CASE WHEN credit_limit > 0 AND revolving_balance / credit_limit >= 0.8 THEN 1 ELSE 0 END",
                nullable=False,
                description="High utilization risk indicator.",
            ),
        ]

        # Keep only features whose raw dependencies are present in the schema.
        required_cols = {
            "debt_to_income_ratio": {"annual_income", "total_debt"},
            "credit_utilization_ratio": {"credit_limit", "revolving_balance"},
            "delinquency_intensity_12m": {"delinquency_count_12m"},
            "risk_flag_high_utilization": {"credit_limit", "revolving_balance"},
        }

        return [
            feature
            for feature in features
            if required_cols[feature.name].issubset(available)
        ]


class FeatureCalculationValidatorAgent:
    """Agent 2: validates feature expressions and feature-level constraints."""

    def validate_feature_calculations(
        self, workflow_input: WorkflowInput, features: Sequence[FeatureSpec]
    ) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if not features:
            issues.append(
                ValidationIssue(
                    level="error",
                    message="No feature was generated. Check source schema coverage.",
                )
            )
            return issues

        names = [f.name for f in features]
        duplicates = {name for name in names if names.count(name) > 1}
        for dup in sorted(duplicates):
            issues.append(
                ValidationIssue(
                    level="error",
                    message=f"Duplicate feature name detected: {dup}",
                )
            )

        for feature in features:
            if " / " in feature.expression and "CASE WHEN" not in feature.expression and " / 12.0" not in feature.expression:
                issues.append(
                    ValidationIssue(
                        level="warning",
                        message=(
                            f"Feature '{feature.name}' uses division without explicit zero-guard."
                        ),
                    )
                )
            if feature.dtype not in {"double", "int", "bigint", "string", "date"}:
                issues.append(
                    ValidationIssue(
                        level="warning",
                        message=f"Unexpected dtype for '{feature.name}': {feature.dtype}",
                    )
                )

        return issues


class DataQualityGuardAgent:
    """Agent 3: adds NaN, null, and data-quality checks."""

    def build_quality_checks(
        self, workflow_input: WorkflowInput, features: Sequence[FeatureSpec]
    ) -> Dict[str, str]:
        checks: Dict[str, str] = {
            "null_pk": f"{workflow_input.primary_key} IS NULL",
            "duplicate_pk": "__DUPLICATE_PK_CHECK__",
        }

        for feature in features:
            if feature.dtype in {"double", "float"}:
                checks[f"nan_{feature.name}"] = f"isnan({feature.name})"

        return checks


class PySparkCodeGenerator:
    """Final stage: turns validated schema into production-oriented PySpark code."""

    def generate(
        self,
        workflow_input: WorkflowInput,
        features: Sequence[FeatureSpec],
        checks: Dict[str, str],
        issues: Sequence[ValidationIssue],
    ) -> str:
        issue_comment = "\n".join(
            f"# [{issue.level.upper()}] {issue.message}" for issue in issues
        ) or "# No validation issues found"

        feature_selects = ",\n        ".join(
            [f"F.col(\"{workflow_input.primary_key}\")"]
            + [f"F.expr(\"{feature.expression}\").alias(\"{feature.name}\")" for feature in features]
        )

        quality_block = "\n".join(
            [
                (
                    f"{check_name}_df = (\n"
                    f"    feature_df.groupBy(\"{workflow_input.primary_key}\")\n"
                    "    .count()\n"
                    "    .filter(F.col(\"count\") > 1)\n"
                    ")"
                    if expr == "__DUPLICATE_PK_CHECK__"
                    else f"{check_name}_df = feature_df.filter(\"{expr}\")"
                )
                for check_name, expr in checks.items()
            ]
        )

        quality_actions = "\n".join(
            [
                f"if {check_name}_df.limit(1).count() > 0:\n"
                f"    raise ValueError(\"Data quality check failed: {check_name}\")"
                for check_name in checks
            ]
        )

        return f'''from pyspark.storagelevel import StorageLevel
from pyspark.sql import functions as F

{issue_comment}

source_df = spark.table("{workflow_input.source_table}")

feature_df = (
    source_df
    .select(
        {feature_selects}
    )
    .persist(StorageLevel.{workflow_input.cache_level})
)

feature_df.count()  # materialize cache

{quality_block}

{quality_actions}

(
    feature_df
    .write
    .mode("overwrite")
    .format("delta")
    .saveAsTable("{workflow_input.output_table}")
)

feature_df.unpersist()
'''


class CreditRiskFeatureEngineeringWorkflow:
    """Orchestrates all agents from schema design to validated PySpark code."""

    def __init__(self) -> None:
        self.schema_agent = FeatureSchemaAgent()
        self.validator_agent = FeatureCalculationValidatorAgent()
        self.quality_agent = DataQualityGuardAgent()
        self.code_generator = PySparkCodeGenerator()

    def run(self, workflow_input: WorkflowInput) -> WorkflowResult:
        feature_schema = self.schema_agent.build_feature_schema(workflow_input)
        issues = self.validator_agent.validate_feature_calculations(
            workflow_input, feature_schema
        )
        checks = self.quality_agent.build_quality_checks(workflow_input, feature_schema)
        pyspark_code = self.code_generator.generate(
            workflow_input, feature_schema, checks, issues
        )

        return WorkflowResult(
            feature_schema=feature_schema,
            issues=issues,
            pyspark_code=pyspark_code,
        )


if __name__ == "__main__":
    workflow = CreditRiskFeatureEngineeringWorkflow()

    sample_input = WorkflowInput(
        source_table="risk.raw_credit_bureau",
        output_table="risk.feature_credit_risk",
        primary_key="customer_id",
        columns=[
            ColumnSpec(name="customer_id", dtype="string", nullable=False),
            ColumnSpec(name="annual_income", dtype="double"),
            ColumnSpec(name="total_debt", dtype="double"),
            ColumnSpec(name="credit_limit", dtype="double"),
            ColumnSpec(name="revolving_balance", dtype="double"),
            ColumnSpec(name="delinquency_count_12m", dtype="int"),
        ],
    )

    result = workflow.run(sample_input)
    print("Generated features:")
    for feature in result.feature_schema:
        print(f"- {feature.name}: {feature.expression}")

    if result.issues:
        print("\\nValidation issues:")
        for issue in result.issues:
            print(f"- [{issue.level}] {issue.message}")

    print("\\nGenerated PySpark code:\\n")
    print(result.pyspark_code)

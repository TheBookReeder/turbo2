"""
Centralized settings management using Pydantic.
"""

from typing import List

# Pydantic V2 imports
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application settings."""
    model_config = SettingsConfigDict(env_prefix="APP_")

    name: str = "AML Alert Scoring System"
    version: str = "1.0.0"
    environment: str = "development"
    scorer_name: str = "AML-System"


class DenodoSettings(BaseSettings):
    """Denodo-specific settings."""
    model_config = SettingsConfigDict(env_prefix="DENODO_")

    server: str = Field("my-server", alias="SERVER")
    port: int = 9999
    database: str = Field("my-db", alias="SERVER")
    username: str = Field("username", alias="USER")
    password: str = Field("password", alias="PASSWORD")
    ssl: bool = True
    driver_path: str = "driver/denodo-vdp-jdbcdriver.jar"

# TODO get real creds (and put them in .env)
class SqlServerSettings(BaseSettings):
    """SQL Server-specific settings."""
    model_config = SettingsConfigDict(env_prefix="SQL_")

    host: str = Field("my-sql-server", alias="HOST")
    port: int = 4802
    database: str = Field("my-db", alias="DB")
    username: str = Field("username", alias="USER")
    password: str = Field("password", alias="PASSWORD")
    schema_name: str = Field("dbo", alias="SCHEMA")

# TODO: put real creds here also (and put them in .env)
class ADLSSettings(BaseSettings):
    """Azure Data Lake Storage settings."""
    model_config = SettingsConfigDict(env_prefix="ADLS_")

    account_name: str = Field("adls", alias="ACCOUNT_NAME")
    file_system: str = Field("azure", alias="FILE_SYSTEM")
    directory: str = "aml-predictions"
    mount_path: str = "/mnt/adls"


class ModelSettings(BaseSettings):
    """Model configuration settings."""
    model_config = SettingsConfigDict(env_prefix="MODEL_")

    path: str = "models/xgb_model.p"
    threshold: float = 0.80
    version: str = "1.0"
    ohe_path: str = "models/ohe_obj.p"
    expected_columns_path: str = "models/expected_columns.pkl"
    columns_to_drop_path: str = "models/columns_to_drop.pkl"


class ProcessingSettings(BaseSettings):
    """Data processing settings."""
    model_config = SettingsConfigDict(env_prefix="PROCESSING_")

    batch_size: int = 10000
    max_rows: int = 100000
    missing_threshold: float = 0.95
    parallel_workers: int = Field(4, alias="MAX_WORKERS")


class FeatureSettings(BaseModel):  # This can be a BaseModel as it has no env vars
    """Feature engineering settings."""
    categorical_columns: List[str] = [
        "customer_categorization", "alert_risk_category", "classification_type",
        "account_value", "account_type_category", "loan_desc"
    ]
    metadata_columns: List[str] = ["party_key", "alert_id", "p49", "alert_date"]
    output_columns: List[str] = [
        "scoring_id", "party_key", "alert_id", "alert_description", "prediction_label",
        "prediction_probability", "confidence_level", "alert_date", "model_name",
        "model_version", "scoring_timestamp", "scored_by"
    ]
    explanation_columns: List[str] = [
        "explanation_id", "party_key", "alert_id", "feature_name", "feature_value",
        "contribution_score", "explanation_method", "alert_date", "model_name",
        "model_version", "scoring_timestamp"
    ]


class RawDataValidationSettings(BaseModel):
    """Settings for validating the columns of raw input dataframes."""
    acc_prty_data: List[str] = [
        'party_key', 'account_key', 'party_sk', 'account_sk',
        'acct_curr_credit_limit', 'acct_curr_st_account_activity',
        'acct_curr_st_account_value', 'atm_overdraft', 'customer_type',
        'acc_effective_date', 'acc_expiration_date', 'face_amount',
        'household_id', 'acc_is_active', 'is_sensitive_sector', 'is_suspect',
        'is_anonymous_account', 'number_of_loans', 'number_of_related_parties',
        'sam_population_group_cd', 'account_classification_desc',
        'account_product_sk', 'account_type_desc', 'is_high_asset_account',
        'client_net_worth', 'party_effective_date', 'party_expiration_date',
        'party_is_active', 'is_deceased', 'is_dual_citizenship',
        'is_foreign_financial_org', 'is_foreign_official', 'is_insurance_owner',
        'is_investments_owner', 'is_loan_owner', 'is_long_saving_owner',
        'is_mortgage_owner', 'is_non_resident', 'is_online_customer',
        'is_our_employee', 'is_private_banking_client', 'is_saving_owner',
        'number_of_dependents', 'number_of_subpoenas', 'sam_is_aml_suspect',
        'tax_bracket_sk', 'entity_sk', 'is_external', 'is_financial_org',
        'is_government_owned'
    ]
    risk_data: List[str] = ['entity_key', 'risk_level_code_cd', 'ref_entity_sk']
    loans_data: List[str] = [
        'loan_key', 'anticipated_num_of_install', 'anticipated_settlement_date',
        'delinquency_status', 'down_payment', 'installment_value',
        'last_payment_date', 'loan_amount', 'loan_date', 'loan_number',
        'loan_status_date', 'number_of_payments', 'opening_commission',
        'outstanding_loan_balance', 'total_repayments_value', 'account_sk',
        'loan_category_sk', 'loan_curr_sk', 'loan_status_desc', 'loan_type_sk',
        'entity_sk', 'res_stm_strt_tm'
    ]
    alerts_data: List[str] = [
        'html_file_key', 'alert_internal_id', 'entity_type_id', 'alert_date',
        'alert_type_id', 'status_id', 'deleted', 'p11', 'p12', 'p13', 'p14',
        'p15', 'p16', 'p17', 'p18', 'p19', 'p20', 'p21', 'p22', 'p23', 'p24',
        'p25', 'p26', 'p27', 'p28', 'p29', 'p30', 'p31', 'p32', 'p33', 'p34',
        'p35', 'p36', 'p37', 'p38', 'p39', 'p40', 'p41', 'p42', 'p43', 'p44',
        'p45', 'p46', 'p47', 'p48', 'p49', 'p50', 'is_case', 'last_update_date',
        'closed_date', 'create_date', 'score', 'alert_id',
        'alert_type_internal_id', 'entity_id', 'alert_name',
        'priority_internal_id', 'details'
    ]

class ConfidenceSettings(BaseSettings):
    """Confidence level settings."""
    model_config = SettingsConfigDict(env_prefix="CONFIDENCE_")

    low_threshold: float = Field(0.80, alias="LOW")
    high_threshold: float = Field(0.90, alias="HIGH")


class ExplanationSettings(BaseSettings):
    """Model explanation settings."""
    model_config = SettingsConfigDict(env_prefix="EXPLANATIONS_")

    enabled: bool = True
    top_n: int = 7
    method: str = "SHAP"


class QuerySettings(BaseSettings):
    """Query settings."""
    model_config = SettingsConfigDict(env_prefix="QUERY_")

    inference_queries_path: str = "queries/inference_queries.sql"


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    model_config = SettingsConfigDict(env_prefix="LOG_")

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/aml_inference.log"
    max_size: int = 10485760  # 10MB
    backup_count: int = 5


class MonitoringSettings(BaseSettings):
    """Monitoring configuration."""
    model_config = SettingsConfigDict(env_prefix="MONITORING_")

    enabled: bool = True
    metrics_port: int = 8000
    health_check_interval: int = 60


class Settings(BaseSettings):
    """Main settings container."""
    # This model_config will load the .env file for all nested models
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    denodo: DenodoSettings = DenodoSettings()
    sql_server: SqlServerSettings = SqlServerSettings()
    app: AppSettings = AppSettings()
    adls: ADLSSettings = ADLSSettings()
    model: ModelSettings = ModelSettings()
    processing: ProcessingSettings = ProcessingSettings()
    features: FeatureSettings = FeatureSettings()
    raw_data_validation: RawDataValidationSettings = RawDataValidationSettings()
    confidence: ConfidenceSettings = ConfidenceSettings()
    explanations: ExplanationSettings = ExplanationSettings()
    queries: QuerySettings = QuerySettings()
    logging: LoggingSettings = LoggingSettings()
    monitoring: MonitoringSettings = MonitoringSettings()

    @field_validator('app')
    def validate_environment(cls, v: AppSettings) -> AppSettings:
        """Validate environment setting."""
        valid_envs = ['development', 'staging', 'production']
        if v.environment not in valid_envs:
            raise ValueError(f"Environment must be one of {valid_envs}")
        return v
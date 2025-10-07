__author__ = 'Risuna Nkolele, Timothy Reeder'

import logging
import os
import pickle
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config.config_loader import ConfigLoader
from utils.directory_manager import DirectoryManager
from src.connectors.denodo_connection import DenodoConnector
from src.connectors.data_pull import PullData
from src.writer.data_writer import DataWriter
from src.pipeline.preprocess import Preprocessor

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==============================================================================
# Configuration & Artifacts
# ==============================================================================
@dataclass(frozen=True)
class InferenceConfig:
    # Filenames
    ohe_filename: str
    expected_cols_filename: str
    cols_to_drop_filename: str
    model_filename: str

    # Columns
    meta_cols: Tuple[str, ...]
    meta_rename_map: Dict[str, str]
    categorical_columns: List[str]

    # Thresholds & confidence bins
    threshold: float = 0.80
    conf_low_upper: float = 0.80   # < low
    conf_medium_upper: float = 0.90  # [low, medium) else high
    # Output schemas
    prediction_columns: Optional[List[str]] = None
    explanation_columns: Optional[List[str]] = None

    # Misc
    model_version: str = "1.0"
    scored_by: str = "system"
    explanations_enabled: bool = True
    explanations_top_n: int = 7

    # ADLS locations
    adls_file_system: str = ""
    adls_directory: str = ""


@dataclass
class PreprocessorArtifacts:
    ohe: object
    expected_columns: List[str]
    columns_to_drop: List[str]


def load_preprocessor_artifacts(dirs, config):
    try:
        ohe_path = dirs.models_path / config['ohe']['filename']
        ex_cols_path = dirs.config_path / config['cols']['expected_cols']
        drop_path = dirs.config_path / config['cols']['cols_to_drop']

        with open(ohe_path, 'rb') as f:
            ohe = pickle.load(f)
        with open(ex_cols_path, 'rb') as f:
            expected_columns = list(pickle.load(f))
        with open(drop_path, 'rb') as f:
            columns_to_drop = list(pickle.load(f))

        logger.info("Loaded preprocessing artifacts.")
        return PreprocessorArtifacts(ohe=ohe, expected_columns=expected_columns, columns_to_drop=columns_to_drop)
    except Exception:
        logger.exception("Failed to load preprocessing artifacts.")
        raise

# ==========================================================================================
# Orchestrator
# ==========================================================================================

class InferenceRunner:
    """
    Orchestrates the end-to-end inference pipeline with explicit inputs/outputs.
    """

    def __init__(self):
        self.connector = DenodoConnector()
        self.writer = DataWriter()
        self.dirs = DirectoryManager()
        self.config = ConfigLoader.load_config()

        # Build InferenceConfig from your dict config
        self.inf_cfg = InferenceRunner._build_inference_cfg(self.config)

        # Preprocessor (artifacts loaded once)
        artifacts = load_preprocessor_artifacts(self.dirs, self.config)
        self.preprocessor = Preprocessor(artifacts,
                                         self.inf_cfg.categorical_columns)

        # Model
        if model_runner is None:
            model_path = self.dirs.models_path / self.inf_cfg.model_filename
            model_runner = ModelRunner.from_path(model_path, threshold=self.inf_cfg.threshold)
        self.model_runner = model_runner

        # Formatter
        if prediction_formatter is None:
            prediction_formatter = PredictionFormatter(
                label_map=self.config.get('outputs', {}).get('label_map', None),
                lo=self.inf_cfg.conf_low_upper,
                hi=self.inf_cfg.conf_medium_upper,
            )
        self.prediction_formatter = prediction_formatter

        # Explainer
        if explainer is None and self.inf_cfg.explanations_enabled:
            explainer = Explainer(model=self.model_runner._model, top_n=self.inf_cfg.explanations_top_n)
        self.explainer = explainer

        # Data
        self.data_puller = PullData(connector=self.connector)

    # ---------- run ----------
    def run(self) -> RunResult:
        try:
            # 1) Pull
            df_dict = self.data_puller.pull()
            logger.info("Inference data pulled.")

            # 2) Clean
            cleaned = self.preprocessor.clean(
                df_dict=df_dict,
                threshold=float(self.config.get('data_fetch', {}).get('threshold', 0.0))
            )

            # 3) Feature generation & assembly
            feat_dict = self.preprocessor.generate_features(cleaned)
            assembled = self.preprocessor.assemble_features(feat_dict)

            if assembled.empty:
                logger.warning("Assembled features are empty; writing empty outputs.")
                self._write_empty_outputs()
                return RunResult(True, "No data to score.", 0, True)

            # 4) Metadata
            meta = self.preprocessor.extract_metadata(
                df=assembled,
                meta_cols=self.inf_cfg.meta_cols,
                rename_map=self.inf_cfg.meta_rename_map
            )

            # 5) Prepare model matrix
            x_final = self.preprocessor.prepare_model_matrix(assembled, fill_missing=0.0)
            if x_final.empty:
                logger.warning("Final model matrix is empty; writing empty outputs.")
                self._write_empty_outputs()
                return RunResult(True, "No data to score (post-prep).", 0, True)

            # 6) Predict
            preds = self.model_runner.predict(x_final)

            # 7) Format scored DF
            model_name = os.path.splitext(os.path.basename(self.inf_cfg.model_filename))[0]
            scored_df = self.prediction_formatter.build_predictions_df(
                metadata=meta,
                preds=preds,
                model_name=model_name,
                model_version=self.inf_cfg.model_version,
                scored_by=self.inf_cfg.scored_by,
                selected_columns=self.inf_cfg.prediction_columns
            )

            # 8) Write predictions
            self._write_predictions(scored_df)

            # 9) Explanations (optional)
            if self.explainer is not None:
                expl_df = self.explainer.explain(x_final, base_df=scored_df)
                if self.inf_cfg.explanation_columns:
                    expl_df = expl_df.reindex(columns=self.inf_cfg.explanation_columns)
                self._write_explanations(expl_df)

            return RunResult(True, "Inference complete.", rows_scored=len(scored_df), wrote_outputs=True)

        except Exception as e:
            logger.exception(f"Inference failed: {e}")
            return RunResult(False, str(e), 0, False)

    # ---------- helpers ----------
    def _write_predictions(self, df: pd.DataFrame) -> None:
        try:
            self.writer.write_to_sql(df, table_name='aml_predictions')
        except Exception as e:
            logger.warning(f"Failed to write predictions to SQL: {e}")

        try:
            today = datetime.now(timezone.utc).strftime("%y%m%d")
            predictions_filename = f"AML_PREDICTIONS_{today}.csv"
            self.writer.write_to_adls(
                df=df,
                file_system_name=self.inf_cfg.adls_file_system,
                directory_name=self.inf_cfg.adls_directory,
                file_name=predictions_filename
            )
        except Exception as e:
            logger.warning(f"Failed to write predictions to ADLS: {e}")

    def _write_explanations(self, df: pd.DataFrame) -> None:
        if df.empty:
            logger.info("No explanations to write (empty).")
            return

        try:
            self.writer.write_to_sql(df, table_name='aml_model_explainer')
        except Exception as e:
            logger.warning(f"Failed to write explanations to SQL: {e}")

        try:
            today = datetime.now(timezone.utc).strftime("%y%m%d")
            expl_filename = f"AML_MODEL_EXPLAINER_{today}.csv"
            self.writer.write_to_adls(
                df=df,
                file_system_name=self.inf_cfg.adls_file_system,
                directory_name=self.inf_cfg.adls_directory,
                file_name=expl_filename
            )
        except Exception as e:
            logger.warning(f"Failed to write explanations to ADLS: {e}")

    def _write_empty_outputs(self) -> None:
        today = datetime.now(timezone.utc).strftime("%y%m%d")
        pred_cols = self.inf_cfg.prediction_columns or []
        exp_cols = self.inf_cfg.explanation_columns or []

        try:
            self.writer.write_empty_predictions(
                columns=pred_cols,
                file_system_name=self.inf_cfg.adls_file_system,
                directory_name=self.inf_cfg.adls_directory,
                file_name=f"AML_PREDICTIONS_{today}.csv"
            )
            logger.info("Wrote empty predictions CSV to ADLS.")
        except Exception as e:
            logger.warning(f"Failed to write empty predictions: {e}")

        try:
            self.writer.write_empty_explanations(
                columns=exp_cols,
                file_system_name=self.inf_cfg.adls_file_system,
                directory_name=self.inf_cfg.adls_directory,
                file_name=f"AML_MODEL_EXPLAINER_{today}.csv"
            )
            logger.info("Wrote empty explanations CSV to ADLS.")
        except Exception as e:
            logger.warning(f"Failed to write empty explanations: {e}")

    # ---------- config mapping ----------
    @staticmethod
    def _build_inference_cfg(cfg):
        # Safe helpers
        def get_list(d, path, default=None):
            try:
                for k in path[:-1]:
                    d = d[k]
                val = d[path[-1]]
                return list(val) if isinstance(val, (list, tuple)) else (default or [])
            except Exception:
                return default or []

        def get_str(d, path, default=""):
            try:
                for k in path[:-1]:
                    d = d[k]
                return str(d[path[-1]])
            except Exception:
                return default

        def get_float(d, path, default=0.0):
            try:
                for k in path[:-1]:
                    d = d[k]
                return float(d[path[-1]])
            except Exception:
                return default

        meta_cols = tuple(get_list(cfg, ['cols', 'meta'], ['party_key', 'alert_id', 'p49', 'alert_date']))
        meta_rename = cfg.get('cols', {}).get('meta_rename', {'p49': 'alert_description'})

        return InferenceConfig(
            ohe_filename=get_str(cfg, ['ohe', 'filename']),
            expected_cols_filename=get_str(cfg, ['cols', 'expected_cols']),
            cols_to_drop_filename=get_str(cfg, ['cols', 'cols_to_drop']),
            model_filename=get_str(cfg, ['model', 'filename']),
            meta_cols=meta_cols,
            meta_rename_map=meta_rename,
            categorical_columns=get_list(cfg, ['cols', 'categorical'], []),
            threshold=get_float(cfg, ['model', 'threshold'], 0.80),
            conf_low_upper=get_float(cfg, ['confidence', 'low_upper'], 0.80),
            conf_medium_upper=get_float(cfg, ['confidence', 'medium_upper'], 0.90),
            prediction_columns=get_list(cfg, ['outputs', 'prediction_columns'], None),
            explanation_columns=get_list(cfg, ['outputs', 'explanation_columns'], None),
            model_version=get_str(cfg, ['model', 'version'], '1.0'),
            scored_by=get_str(cfg, ['scoring', 'scored_by'], 'system'),
            explanations_enabled=bool(cfg.get('explanations', {}).get('enabled', True)),
            explanations_top_n=int(cfg.get('explanations', {}).get('top_n', 7)),
            adls_file_system=get_str(cfg, ['adls_path', 'file_system_name']),
            adls_directory=get_str(cfg, ['adls_path', 'directory_name']),
        )

# ==============================================================================
# Model & Prediction formatting
# ==============================================================================

@dataclass
class PredictionResult:
    scores: pd.Series        # probability for positive class (or NaN)
    labels: pd.Series        # 0/1 labels
    threshold: float


class ModelRunner:
    def __init__(self, model, threshold: float):
        self._model = model
        self._threshold = float(threshold)

    @classmethod
    def from_path(cls, model_path: Path, threshold: float):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return cls(model=model, threshold=threshold)

    def predict(self, x_final: pd.DataFrame) -> PredictionResult:
        if x_final.empty:
            return PredictionResult(
                scores=pd.Series([], dtype=float),
                labels=pd.Series([], dtype=int),
                threshold=self._threshold
            )
        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba(x_final)[:, 1]
            labels = (proba >= self._threshold).astype(int)
            return PredictionResult(
                scores=pd.Series(proba, index=x_final.index, name="prediction_probability"),
                labels=pd.Series(labels, index=x_final.index, name="predicted_flag"),
                threshold=self._threshold
            )
        preds = self._model.predict(x_final)
        scores = pd.Series(np.nan, index=x_final.index, name="prediction_probability")
        return PredictionResult(
            scores=scores,
            labels=pd.Series(preds, index=x_final.index, name="predicted_flag"),
            threshold=self._threshold
        )


class PredictionFormatter:
    def __init__(self, label_map=None, lo: float = 0.80, hi: float = 0.90):
        self._label_map = label_map or {1: "Flagged", 0: "Not Flagged"}
        self._lo = float(lo)
        self._hi = float(hi)

    def build_predictions_df(
        self,
        metadata: pd.DataFrame,
        preds: PredictionResult,
        model_name: str,
        model_version: str,
        scored_by: str,
        selected_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        out = metadata.copy()
        out["predicted_flag"] = preds.labels
        out["prediction_label"] = out["predicted_flag"].map(self._label_map)
        out["prediction_probability"] = preds.scores

        # Confidence bands: (<lo), [lo,hi), [hi,inf)
        probs = out["prediction_probability"]
        out["confidence_level"] = np.where(
            probs < self._lo, "Not confident",
            np.where(probs < self._hi, "Moderately confident", "Highly confident")
        )

        out["model_name"] = model_name
        out["model_version"] = model_version
        out["scoring_timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out["scored_by"] = scored_by
        out["scoring_id"] = [str(uuid.uuid4()) for _ in range(len(out))]

        if selected_columns:
            out = out.reindex(columns=selected_columns)
        return out


# ==============================================================================
# SHAP Explainer (optional)
# ==============================================================================

class Explainer:
    def __init__(self, model, top_n: int = 7):
        self._model = model
        self._top_n = int(top_n)

    def explain(self, x_final: pd.DataFrame, base_df: pd.DataFrame) -> pd.DataFrame:
        import shap  # heavy import; keep local if needed
        if x_final.empty or base_df.empty:
            return pd.DataFrame()

        explainer = shap.Explainer(self._model)
        explanation = explainer(x_final)

        # Preferred unified API
        sv = explanation.values if hasattr(explanation, "values") else explanation
        shap_df = pd.DataFrame(sv, columns=x_final.columns, index=x_final.index)

        top_idx = shap_df.abs().apply(lambda x: x.nlargest(self._top_n).index.tolist(), axis=1)

        contribution_scores, feature_values = [], []
        for i, feats in top_idx.items():
            contribution_scores.append([shap_df.loc[i, c] for c in feats])
            feature_values.append([x_final.loc[i, c] for c in feats])

        out = base_df.copy()
        out["feature_name"] = top_idx
        out["contribution_score"] = contribution_scores
        out["feature_value"] = feature_values

        out = out.explode(["feature_name", "contribution_score", "feature_value"])
        out["explanation_method"] = "SHAP"
        out["explanation_id"] = [str(uuid.uuid4()) for _ in range(len(out))]
        return out


# ==============================================================================
# Run result
# ==============================================================================

@dataclass
class RunResult:
    success: bool
    message: str
    rows_scored: int = 0
    wrote_outputs: bool = False
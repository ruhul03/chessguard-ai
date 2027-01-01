export interface WdlWhite {
  win: number;
  draw: number;
  loss: number;
}

export interface EngineLine {
  rank: number;
  uci: string;
  san: string;
  cp_white: number;
  mate_white: number | null;
  win_pct_white: number;
  draw_pct: number;
  loss_pct_white: number;
  pv_san?: string[];
}

export interface LiveEvalPayload {
  fen: string;
  turn: 'white' | 'black';
  is_game_over?: boolean;
  depth?: number;
  nps?: number;
  cp_white: number;
  mate_white: number | null;
  wdl_white: WdlWhite;
  lines: EngineLine[];
  pass?: 'fast' | 'deep';
  error?: string;
}

export interface PlyAnalysis {
  ply: number;
  move_number: number;
  color: 'white' | 'black';
  san: string;
  uci: string;
  fen_before: string;
  fen_after: string;
  best_move_uci: string;
  best_move_san: string;
  eval_before_cp_white: number;
  eval_after_cp_white: number;
  cpl: number;
  win_prob_before: number;
  win_prob_after: number;
  win_prob_loss: number;
  wdl_after_white: [number, number, number];
  is_top1: boolean;
  is_top2: boolean;
  is_top3: boolean;
  eval_gap_top1_top2: number;
  quality: 'Best' | 'Excellent' | 'Good' | 'Inaccuracy' | 'Mistake' | 'Blunder';
  clock_seconds: number | null;
  move_time_seconds: number | null;
  top_lines: EngineLine[];
}

export interface ModelPrediction {
  key: string;
  name: string;
  cheat_probability: number;
  prediction: string;
  flagged: boolean;
}

export interface LocalShapDriver {
  feature: string;
  value: number;
  shap_impact: number;
  direction: 'Engine-Assisted' | 'Human';
}

export interface PlayerVerdict {
  loaded: boolean;
  primary_model?: string;
  primary_cheat_probability?: number;
  ensemble_cheat_probability: number;
  risk_level?: string;
  kmeans_cluster?: number | null;
  local_shap?: LocalShapDriver[];
  monte_carlo?: {
    available: boolean;
    n_simulations?: number;
    joint_p_value?: number;
    p_value_acpl?: number;
    p_value_top1?: number;
    z_score_acpl?: number;
    expected_human_acpl_mean?: number;
    expected_human_acpl_95?: [number, number];
    expected_human_top1_95?: [number, number];
    verdict?: string;
  };
  predictions: ModelPrediction[];
}

export interface QualitySummary {
  accuracy_pct: number;
  counts: {
    Best: number;
    Excellent: number;
    Good: number;
    Inaccuracy: number;
    Mistake: number;
    Blunder: number;
  };
}

export interface PlayerReport {
  features?: Record<string, number | boolean | null>;
  verdict?: PlayerVerdict;
  quality_summary?: QualitySummary;
  error?: string;
}

export interface BatchAuditGameRow {
  label: string;
  matchup: string;
  side: string;
  elo: number;
  plies: number;
  acpl: number;
  top1_match_rate: number;
  accuracy_pct: number;
  primary_cheat_probability: number;
  ensemble_cheat_probability: number;
  risk_level: string;
  monte_carlo_p: number | null;
}

export interface BatchAuditResponse {
  target_player: string;
  games_analyzed: number;
  summary: {
    mean_xgb_cheat_prob: number;
    mean_ensemble_cheat_prob: number;
    mean_acpl: number;
    mean_accuracy_pct: number;
    mean_top1_match_rate: number;
    flagged_games: number;
    aggregated_verdict: string;
  };
  games: BatchAuditGameRow[];
}

export type ReviewTag =
  | 'Brilliant'
  | 'Great'
  | 'Best'
  | 'Excellent'
  | 'Good'
  | 'Book'
  | 'Inaccuracy'
  | 'Mistake'
  | 'Miss'
  | 'Blunder';

export interface PlyReviewMeta {
  ply: number;
  tag: ReviewTag;
  coach_comment: string;
}

export interface SideReviewSummary {
  accuracy_pct: number;
  acpl: number;
  estimated_rating: number;
  counts: Record<ReviewTag, number>;
  phases: {
    opening: number | null;
    middlegame: number | null;
    endgame: number | null;
  };
}

export interface ReviewKeyMoment {
  ply_idx: number;
  ply: number;
  color: 'white' | 'black';
  move: string;
  tag: ReviewTag;
  win_prob_loss: number;
  comment: string;
}

export interface GameReviewPayload {
  opening: {
    eco: string;
    name: string;
    book_plies: number;
  };
  ply_reviews: PlyReviewMeta[];
  white: SideReviewSummary;
  black: SideReviewSummary;
  key_moments: ReviewKeyMoment[];
}

export interface GameReviewResponse {
  headers: Record<string, string>;
  total_plies: number;
  plies: PlyAnalysis[];
  game_review: GameReviewPayload;
}

export interface AnalyzePGNResponse {
  headers: Record<string, string>;
  total_plies: number;
  plies: PlyAnalysis[];
  white_report: PlayerReport;
  black_report: PlayerReport;
  game_review?: GameReviewPayload;
}

export interface ModelMetricRow {
  key: string;
  name: string;
  cv_best_f1: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  f1_ci_95: [number, number];
  roc_auc: number;
  pr_auc: number;
  train_seconds: number;
  test_infer_ms: number;
  best_params: Record<string, unknown>;
  confusion_matrix: number[][];
  slices: {
    elo_brackets: Record<string, { count: number; accuracy: number; f1: number }>;
    cheat_modes: Record<string, { count: number; detection_accuracy: number }>;
  };
}

export interface EvaluationSummary {
  dataset: {
    total_samples: number;
    train_samples: number;
    test_samples: number;
    human_samples: number;
    cheat_samples: number;
    features: string[];
  };
  models: ModelMetricRow[];
  feature_importance: { feature: string; importance: number; method: string }[];
  unsupervised_kmeans?: {
    optimal_k: number;
    optimal_silhouette_train: number;
    optimal_silhouette_test: number;
    ari_optimal_k: number;
    nmi_optimal_k: number;
    ari_k2: number;
    nmi_k2: number;
    pca_explained_variance: number[];
    k_sweep: { k: number; inertia: number; silhouette_train: number; silhouette_test: number }[];
    cluster_profiles: {
      cluster: number;
      count: number;
      cheat_rate: number;
      mean_acpl: number;
      mean_top1_match_rate: number;
      mean_win_prob_loss: number;
      mean_elo: number;
    }[];
  };
  threshold_analysis?: {
    threshold: number;
    precision: number;
    recall: number;
    f1_score: number;
    false_positive_rate: number;
    false_positives: number;
  }[];
  external_tos_validation?: {
    available: boolean;
    checked_users?: number;
    tos_accounts_found?: number;
    games_evaluated?: number;
    mean_xgb_cheat_prob?: number;
    note?: string;
  };
  plots: string[];
}

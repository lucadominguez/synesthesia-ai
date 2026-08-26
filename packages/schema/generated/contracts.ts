/* TypeScript */
//
// THIS FILE IS GENERATED FROM contracts.schema.json (which itself is
// generated from the synesthesia-contracts Python package).
// DO NOT EDIT BY HAND. Regenerate with:
//   npm run generate --workspace packages/schema
//

export type Amplitude = number;
export type Kind = "none" | "pulse" | "drift" | "tremor";
export type PeriodMs = number;
export type DocumentId = string;
export type End = number;
export type Language = string;
export type PassageId = string;
export type Start = number;
export type Text = string;
export type BasisVersion = string;
/**
 * @minItems 1
 */
export type DatasetManifests = [string, ...string[]];
export type FontFileSha256 = string;
export type Id = string;
export type ModelMode = "fixture" | "real";
export type NeuralFeaturesSha256 = string;
export type PolicyVersion = string;
export type RealInference = boolean;
export type SourceTextSha256 = string;
export type StyleVectorSha256 = string;
export type TextEncoder = string;
export type TribeCheckpoint = string;
export type TribeSourceRevision = string;
export type Confidence = number;
export type End1 = number;
export type ProvenanceId = string;
export type Start1 = number;
export type BaselineEm = number;
export type FontFamily = string;
export type FontSlant = number;
export type FontWeight = number;
export type FontWidth = number;
export type LetterSpacingEm = number;
/**
 * @minItems 3
 * @maxItems 3
 */
export type Oklch = [OkLchLightness, OkLchChroma, OkLchHue];
export type OkLchLightness = number;
export type OkLchChroma = number;
export type OkLchHue = number;
export type Scale = number;
export type WordSpacingEm = number;

/**
 * Canonical neural style contracts for the Synesthesia AI pipeline. Passage and StyleSpan offsets are half-open Unicode code-point offsets, NOT UTF-16 indexes or byte offsets.
 */
export interface ContractsBundle {
  motion?: Motion | null;
  passage?: Passage | null;
  provenance?: ProvenanceRecord | null;
  style_span?: StyleSpan | null;
  style_vector?: StyleVector | null;
}
/**
 * Kinetic style motion, with consistency rules tying kind to its params.
 *
 * This interface was referenced by `ContractsBundle`'s JSON-Schema
 * via the `definition` "Motion".
 */
export interface Motion {
  amplitude?: Amplitude;
  kind?: Kind;
  period_ms?: PeriodMs;
}
/**
 * A passage of source text annotated by its offset span.
 *
 * ``start``/``end`` are half-open Unicode code-point offsets into ``text``
 * (i.e. ``end - start == len(text)`` under Python code-point semantics), not
 * UTF-16 indexes or byte offsets. ``end > start`` always.
 *
 * This interface was referenced by `ContractsBundle`'s JSON-Schema
 * via the `definition` "Passage".
 */
export interface Passage {
  document_id: DocumentId;
  end: End;
  language: Language;
  passage_id: PassageId;
  start: Start;
  text: Text;
}
/**
 * Full provenance for a style vector: lineage, encoder, and hashes.
 *
 * This interface was referenced by `ContractsBundle`'s JSON-Schema
 * via the `definition` "ProvenanceRecord".
 */
export interface ProvenanceRecord {
  basis_version: BasisVersion;
  dataset_manifests: DatasetManifests;
  font_file_sha256: FontFileSha256;
  id: Id;
  model_mode: ModelMode;
  neural_features_sha256: NeuralFeaturesSha256;
  policy_version: PolicyVersion;
  real_inference: RealInference;
  source_text_sha256: SourceTextSha256;
  style_vector_sha256: StyleVectorSha256;
  text_encoder: TextEncoder;
  tribe_checkpoint: TribeCheckpoint;
  tribe_source_revision: TribeSourceRevision;
}
/**
 * A style applied to a range of a passage.
 *
 * Offsets are half-open Unicode code-point offsets.
 *
 * This interface was referenced by `ContractsBundle`'s JSON-Schema
 * via the `definition` "StyleSpan".
 */
export interface StyleSpan {
  confidence: Confidence;
  end: End1;
  provenance_id: ProvenanceId;
  start: Start1;
  style: StyleVector;
}
/**
 * A fully-specified neural style vector.
 *
 * This interface was referenced by `ContractsBundle`'s JSON-Schema
 * via the `definition` "StyleVector".
 */
export interface StyleVector {
  baseline_em: BaselineEm;
  font_family: FontFamily;
  font_slant: FontSlant;
  font_weight: FontWeight;
  font_width: FontWidth;
  letter_spacing_em: LetterSpacingEm;
  motion?: Motion;
  oklch: Oklch;
  scale: Scale;
  word_spacing_em: WordSpacingEm;
}

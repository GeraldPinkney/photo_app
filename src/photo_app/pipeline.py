"""Core photo analysis pipeline orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from photo_app.analyzers.dedup import BurstCandidate, cluster, dhash, select_representatives
from photo_app.analyzers.exif import extract_exif_and_image
from photo_app.analyzers.faces import FaceSmileAnalyzer
from photo_app.analyzers.quality import analyze_quality, sharpness_weights
from photo_app.classifiers.base import Classifier
from photo_app.models import (
    AdmissionConfig,
    DeduplicationConfig,
    Photo,
    PhotoAnalysis,
)
from photo_app.scanner import scan_photos


class PhotoPipeline:
    """Orchestrates photo discovery, Stage 1 local analysis, and Stage 2 visual classification."""

    def __init__(
        self,
        classifier: Classifier | None = None,
        *,
        categories: Sequence[str] = (),
        tags: Sequence[str] = (),
        exclusions: Sequence[str] = (),
        run_stage1: bool = True,
        admission_config: AdmissionConfig | None = None,
        dedup_config: DeduplicationConfig | None = None,
        skip_stage2_if_rejected: bool = False,
        face_analyzer: FaceSmileAnalyzer | None = None,
    ) -> None:
        self._classifier = classifier
        self._categories = tuple(categories)
        self._tags = tuple(tags)
        self._exclusions = tuple(exclusions)
        self._run_stage1 = run_stage1
        self._admission_config = admission_config or AdmissionConfig()
        self._dedup_config = dedup_config or DeduplicationConfig()
        self._skip_stage2_if_rejected = skip_stage2_if_rejected
        self._face_analyzer = face_analyzer

    def _run_stage1_single(self, photo: Photo) -> PhotoAnalysis:
        exif_meta, image, error = extract_exif_and_image(photo.path, name_hint=photo.rel_path)
        if image is None:
            return PhotoAnalysis(photo=photo, exif=exif_meta, error=error)
        try:
            quality = analyze_quality(
                image,
                rel_path=photo.rel_path,
                config=self._admission_config,
            )
            photo_dhash = dhash(image)
        finally:
            image.close()
        return PhotoAnalysis(
            photo=photo,
            exif=exif_meta,
            quality=quality,
            dhash=photo_dhash,
        )

    def _run_stage2(self, analysis: PhotoAnalysis) -> PhotoAnalysis:
        updated = analysis
        if self._classifier is not None and not (
            self._skip_stage2_if_rejected and self._should_skip_stage2(updated)
        ):
            classification = self._classifier.classify(
                updated.photo,
                categories=self._categories,
                tags=self._tags,
                exclusions=self._exclusions,
            )
            updated = replace(updated, classification=classification)
        if self._face_analyzer is not None and not (
            self._skip_stage2_if_rejected and self._should_skip_stage2(updated)
        ):
            faces = self._face_analyzer.analyze(updated.photo)
            updated = replace(updated, faces=faces)
        return updated

    @staticmethod
    def _should_skip_stage2(analysis: PhotoAnalysis) -> bool:
        if analysis.error is not None:
            return True
        if analysis.quality is not None and analysis.quality.admission_reject is not None:
            return True
        return not analysis.is_cluster_representative

    def analyze_photo(self, photo: Photo) -> PhotoAnalysis:
        """Analyze a single photo with configured pipeline stages."""
        analysis = self._run_stage1_single(photo) if self._run_stage1 else PhotoAnalysis(photo)
        return self._run_stage2(analysis)

    def analyze_directory(
        self,
        root: Path,
        *,
        recursive: bool = True,
    ) -> list[PhotoAnalysis]:
        """Scan ``root`` and analyze all discovered photos in deterministic order."""
        photos = scan_photos(root, recursive=recursive)
        if not self._run_stage1:
            return [self._run_stage2(PhotoAnalysis(photo=photo)) for photo in photos]

        stage1_results = [self._run_stage1_single(photo) for photo in photos]

        # Batch Stage 1: rank-percentile sharpness weights and burst deduplication.
        sharpness_by_rel = {
            item.photo.rel_path: item.quality.sharpness
            for item in stage1_results
            if item.quality is not None
        }
        weights_by_rel = sharpness_weights(sharpness_by_rel)

        burst_candidates = [
            BurstCandidate(
                rel_path=item.photo.rel_path,
                dhash=item.dhash,
                captured_at=item.exif.captured_at if item.exif is not None else None,
                sharpness=item.quality.sharpness if item.quality is not None else 0.0,
            )
            for item in stage1_results
            if item.dhash is not None
        ]
        clusters = cluster(burst_candidates, config=self._dedup_config)
        representatives = select_representatives(burst_candidates, clusters)

        enriched: list[PhotoAnalysis] = []
        for item in stage1_results:
            rel_path = item.photo.rel_path
            quality = item.quality
            if quality is not None and rel_path in weights_by_rel:
                quality = replace(quality, sharpness_weight=weights_by_rel[rel_path])

            cluster_id = clusters.get(rel_path)
            is_rep = True
            if cluster_id is not None:
                is_rep = representatives.get(cluster_id) == rel_path

            updated = replace(
                item,
                quality=quality,
                cluster_id=cluster_id,
                is_cluster_representative=is_rep,
            )
            enriched.append(self._run_stage2(updated))

        return enriched


def classify_directory(
    root: Path,
    classifier: Classifier | None = None,
    *,
    categories: Sequence[str] = (),
    tags: Sequence[str] = (),
    exclusions: Sequence[str] = (),
    recursive: bool = True,
    run_stage1: bool = True,
    admission_config: AdmissionConfig | None = None,
    dedup_config: DeduplicationConfig | None = None,
    skip_stage2_if_rejected: bool = False,
) -> list[PhotoAnalysis]:
    """Convenience wrapper around :class:`PhotoPipeline` for directory analysis."""
    pipeline = PhotoPipeline(
        classifier,
        categories=categories,
        tags=tags,
        exclusions=exclusions,
        run_stage1=run_stage1,
        admission_config=admission_config,
        dedup_config=dedup_config,
        skip_stage2_if_rejected=skip_stage2_if_rejected,
    )
    return pipeline.analyze_directory(root, recursive=recursive)

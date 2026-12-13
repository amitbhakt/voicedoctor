"""Trace ingestors for voicedoctor analyze."""

from voicedoctor.trace.ingestors.base import BaseTraceIngestor
from voicedoctor.trace.ingestors.dograh_run import DograhRunIngestor
from voicedoctor.trace.ingestors.otlp import OTLPIngestor

__all__ = ["BaseTraceIngestor", "DograhRunIngestor", "OTLPIngestor"]

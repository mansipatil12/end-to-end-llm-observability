"""OpenTelemetry SDK configuration: TracerProvider, Resource, exporter.

Call configure_telemetry() once at process startup, before any spans are
created and before FastAPI starts handling requests.
"""

from __future__ import annotations

import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from app.config import settings

logger = logging.getLogger(__name__)


def configure_telemetry() -> TracerProvider:
    """Build and register the global TracerProvider.

    The Resource carries service-level identity (name, environment) that is
    attached to every span emitted by this process. The exporter is chosen
    by OTEL_EXPORTER so the same instrumentation can be pointed at a console,
    Jaeger, Tempo, or an LLM-specific backend like Phoenix without touching
    application code.
    """
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "deployment.environment": settings.otel_environment,
        }
    )

    provider = TracerProvider(resource=resource)

    if settings.otel_exporter == "otlp":
        exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        logger.info("OTel exporter: OTLP -> %s", settings.otel_exporter_otlp_endpoint)
    else:
        # SimpleSpanProcessor flushes synchronously, which keeps console
        # output in request order — useful when reading traces by eye.
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        logger.info("OTel exporter: console")

    trace.set_tracer_provider(provider)
    return provider


def get_tracer():
    return trace.get_tracer("llm_observability_demo")

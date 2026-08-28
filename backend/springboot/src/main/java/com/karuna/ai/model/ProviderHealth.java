package com.karuna.ai.model;

public record ProviderHealth(boolean available, String message, long latencyMs) {
}

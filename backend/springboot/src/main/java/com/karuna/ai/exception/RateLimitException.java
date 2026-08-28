package com.karuna.ai.exception;

public class RateLimitException extends AIException {

	private final String provider;
	private final long retryAfterMs;

	public RateLimitException(String provider, long retryAfterMs) {
		super("Rate limit exceeded for provider: " + provider + ". Retry after " + retryAfterMs + "ms");
		this.provider = provider;
		this.retryAfterMs = retryAfterMs;
	}

	public String getProvider() {
		return provider;
	}

	public long getRetryAfterMs() {
		return retryAfterMs;
	}
}

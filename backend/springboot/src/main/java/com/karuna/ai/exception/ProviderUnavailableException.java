package com.karuna.ai.exception;

public class ProviderUnavailableException extends AIException {

	public ProviderUnavailableException(String provider) {
		super("AI provider unavailable: " + provider);
	}

	public ProviderUnavailableException(String provider, Throwable cause) {
		super("AI provider unavailable: " + provider, cause);
	}
}

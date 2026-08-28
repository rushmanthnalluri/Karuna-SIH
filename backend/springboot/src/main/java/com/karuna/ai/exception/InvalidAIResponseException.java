package com.karuna.ai.exception;

public class InvalidAIResponseException extends AIException {

	public InvalidAIResponseException(String message) {
		super(message);
	}

	public InvalidAIResponseException(String message, Throwable cause) {
		super(message, cause);
	}
}

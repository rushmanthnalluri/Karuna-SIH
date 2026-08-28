package com.karuna.ai.prompt;

import java.util.Map;

public record PromptVariables(Map<String, String> values) {

	public static PromptVariables of(String key, String value) {
		return new PromptVariables(Map.of(key, value));
	}

	public static PromptVariables of(Map<String, String> values) {
		return new PromptVariables(values);
	}

	public String get(String key) {
		return values.get(key);
	}
}

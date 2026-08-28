package com.karuna.ai.model;

import java.util.List;
import java.util.Map;

public record AIRequest(
		String prompt,
		List<Message> messages,
		Map<String, Object> parameters,
		JsonSchema schema) {

	public record Message(String role, String content) {
	}

	public record JsonSchema(String type, Map<String, Object> schema) {
	}
}

package com.karuna.ai.client;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.karuna.ai.exception.AIException;
import com.karuna.ai.model.AIRequest;

@Component
public class AIClient {

	private static final Logger log = LoggerFactory.getLogger(AIClient.class);

	private final HttpClient httpClient;
	private final ObjectMapper objectMapper;

	public AIClient(ObjectMapper objectMapper) {
		this.objectMapper = objectMapper;
		this.httpClient = HttpClient.newBuilder()
				.connectTimeout(Duration.ofSeconds(30))
				.build();
	}

	public String post(String url, Map<String, String> headers, AIRequest request) {
		try {
			String body = objectMapper.writeValueAsString(request);
			HttpRequest.Builder builder = HttpRequest.newBuilder()
					.uri(URI.create(url))
					.timeout(Duration.ofSeconds(60))
					.header("Content-Type", "application/json");

			headers.forEach(builder::header);

			HttpRequest httpRequest = builder.POST(HttpRequest.BodyPublishers.ofString(body)).build();
			HttpResponse<String> response = httpClient.send(httpRequest, HttpResponse.BodyHandlers.ofString());

			if (response.statusCode() >= 200 && response.statusCode() < 300) {
				return response.body();
			}
			throw new AIException("AI request failed with status " + response.statusCode() + ": " + response.body());
		} catch (IOException | InterruptedException ex) {
			Thread.currentThread().interrupt();
			throw new AIException("AI request failed", ex);
		}
	}
}

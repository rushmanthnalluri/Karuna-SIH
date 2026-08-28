package com.karuna.ai.service;

import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.ProviderHealth;

@Service
public class AIHealthService {

	private static final Logger log = LoggerFactory.getLogger(AIHealthService.class);

	private final List<AIProvider> providers;

	public AIHealthService(List<AIProvider> providers) {
		this.providers = providers;
	}

	public Map<String, Object> health() {
		java.util.HashMap<String, Object> result = new java.util.HashMap<>();
		for (AIProvider provider : providers) {
			ProviderHealth health = provider.health();
			result.put(provider.providerName(), Map.of(
					"available", health.available(),
					"message", health.message(),
					"latencyMs", health.latencyMs()));
		}
		return result;
	}
}

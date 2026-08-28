package com.karuna.ai.config;

import java.time.Duration;
import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.validation.annotation.Validated;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;

@Validated
@ConfigurationProperties(prefix = "karuna.ai")
public class AIConfiguration {

	private boolean enabled;
	private String defaultProvider = "gemini";
	private Duration timeout = Duration.ofSeconds(30);
	private double temperature = 0.7;
	private int maxTokens = 1024;
	private int retryMaxAttempts = 3;
	private Duration retryBaseDelay = Duration.ofMillis(500);
	private RateLimit rateLimit = new RateLimit();
	private boolean logging = true;
	private Gemini gemini = new Gemini();
	private Claude claude = new Claude();
	private OpenAI openai = new OpenAI();

	public boolean isEnabled() {
		return enabled;
	}

	public void setEnabled(boolean enabled) {
		this.enabled = enabled;
	}

	public String getDefaultProvider() {
		return defaultProvider;
	}

	public void setDefaultProvider(String defaultProvider) {
		this.defaultProvider = defaultProvider;
	}

	public Duration getTimeout() {
		return timeout;
	}

	public void setTimeout(Duration timeout) {
		this.timeout = timeout;
	}

	public double getTemperature() {
		return temperature;
	}

	public void setTemperature(double temperature) {
		this.temperature = temperature;
	}

	public int getMaxTokens() {
		return maxTokens;
	}

	public void setMaxTokens(int maxTokens) {
		this.maxTokens = maxTokens;
	}

	public int getRetryMaxAttempts() {
		return retryMaxAttempts;
	}

	public void setRetryMaxAttempts(int retryMaxAttempts) {
		this.retryMaxAttempts = retryMaxAttempts;
	}

	public Duration getRetryBaseDelay() {
		return retryBaseDelay;
	}

	public void setRetryBaseDelay(Duration retryBaseDelay) {
		this.retryBaseDelay = retryBaseDelay;
	}

	public RateLimit getRateLimit() {
		return rateLimit;
	}

	public void setRateLimit(RateLimit rateLimit) {
		this.rateLimit = rateLimit;
	}

	public boolean isLogging() {
		return logging;
	}

	public void setLogging(boolean logging) {
		this.logging = logging;
	}

	public Gemini getGemini() {
		return gemini;
	}

	public void setGemini(Gemini gemini) {
		this.gemini = gemini;
	}

	public Claude getClaude() {
		return claude;
	}

	public void setClaude(Claude claude) {
		this.claude = claude;
	}

	public OpenAI getOpenai() {
		return openai;
	}

	public void setOpenai(OpenAI openai) {
		this.openai = openai;
	}

	public static class RateLimit {
		private int requestsPerMinute = 60;
		private int burstSize = 10;

		public int getRequestsPerMinute() {
			return requestsPerMinute;
		}

		public void setRequestsPerMinute(int requestsPerMinute) {
			this.requestsPerMinute = requestsPerMinute;
		}

		public int getBurstSize() {
			return burstSize;
		}

		public void setBurstSize(int burstSize) {
			this.burstSize = burstSize;
		}
	}

	public static class Gemini {
		private String key;
		private String model = "gemini-1.5-flash";

		public String getKey() {
			return key;
		}

		public void setKey(String key) {
			this.key = key;
		}

		public String getModel() {
			return model;
		}

		public void setModel(String model) {
			this.model = model;
		}
	}

	public static class Claude {
		private String key;
		private String model = "claude-3-5-haiku-20241022";

		public String getKey() {
			return key;
		}

		public void setKey(String key) {
			this.key = key;
		}

		public String getModel() {
			return model;
		}

		public void setModel(String model) {
			this.model = model;
		}
	}

	public static class OpenAI {
		private boolean enabled = false;
		private String key;
		private String model = "gpt-4o-mini";
		private String baseUrl = "https://api.openai.com/v1";

		public boolean isEnabled() {
			return enabled;
		}

		public void setEnabled(boolean enabled) {
			this.enabled = enabled;
		}

		public String getKey() {
			return key;
		}

		public void setKey(String key) {
			this.key = key;
		}

		public String getModel() {
			return model;
		}

		public void setModel(String model) {
			this.model = model;
		}

		public String getBaseUrl() {
			return baseUrl;
		}

		public void setBaseUrl(String baseUrl) {
			this.baseUrl = baseUrl;
		}
	}
}

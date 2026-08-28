package com.karuna.ai.util;

import java.time.Duration;
import java.util.function.Supplier;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import com.karuna.ai.exception.AIException;

@Component
public class RetryUtils {

	private static final Logger log = LoggerFactory.getLogger(RetryUtils.class);

	public <T> T executeWithRetry(Supplier<T> operation, int maxRetries, Duration baseDelay,
			java.util.Set<java.util.function.Predicate<Exception>> nonRetryable) {
		int attempt = 0;
		while (true) {
			try {
				return operation.get();
			} catch (Exception ex) {
				attempt++;
				if (attempt >= maxRetries) {
					throw new AIException("Operation failed after " + attempt + " attempts", ex);
				}
				if (nonRetryable.stream().anyMatch(p -> p.test(ex))) {
					throw ex;
				}
				long delay = baseDelay.toMillis() * (1L << (attempt - 1));
				log.warn("Retryable failure on attempt {}: {}. Retrying in {}ms", attempt, ex.getMessage(), delay);
				try {
					Thread.sleep(delay);
				} catch (InterruptedException ie) {
					Thread.currentThread().interrupt();
					throw new AIException("Retry interrupted", ie);
				}
			}
		}
	}
}

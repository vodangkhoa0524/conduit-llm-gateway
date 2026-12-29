package com.conduit.backendgateway.rag;

/** Truy hoi LOI (embedding, DB, ai-service), khac voi truy hoi thanh cong nhung khong co doan nao. */
public class RetrievalUnavailableException extends RuntimeException {

    public RetrievalUnavailableException(String message, Throwable cause) {
        super(message, cause);
    }
}

package com.conduit.backendgateway.rag;

import com.conduit.backendgateway.repository.KnowledgeBaseRepository.RetrievedChunk;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * Gop hai danh sach xep hang (vector, graph) bang Reciprocal Rank Fusion chuan (Cormack, Clarke, Buettcher,
 * SIGIR 2009): diem = tong 1/(K + hang) tren cac danh sach chua doan do (hang tinh tu 1). Cung cong thuc voi
 * thi nghiem TASK-82 (docs/tasks/2026-11-16/log-hung.md). KHAC ban RRF cua Coze Studio (lay diem lon nhat).
 * Khoa gop = {@link ChunkIdentity} (upload + so doan); hoa diem: doan dung truoc trong danh sach thu nhat (vector).
 */
public final class RrfFusion {

    public static final int K = 60;

    private RrfFusion() {
    }

    /** Doan sau khi gop. distance = 1 - rrf/maxRrf (0 = ca hai danh sach xep dau; cang lon cang xa). */
    public record Fused(String chunkText, String sourceFile, Integer chunkIndex, Double distance, double rrf,
            UUID knowledgeBaseId) implements RetrievedChunk {

        public Fused(String chunkText, String sourceFile, Integer chunkIndex, Double distance, double rrf) {
            this(chunkText, sourceFile, chunkIndex, distance, rrf, null);
        }

        @Override
        public UUID getKnowledgeBaseId() {
            return knowledgeBaseId;
        }
        @Override
        public String getChunkText() {
            return chunkText;
        }

        @Override
        public String getSourceFile() {
            return sourceFile;
        }

        @Override
        public Integer getChunkIndex() {
            return chunkIndex;
        }

        @Override
        public Double getDistance() {
            return distance;
        }
    }

    public static List<RetrievedChunk> fuse(List<RetrievedChunk> first, List<RetrievedChunk> second, int limit) {
        Map<String, double[]> scores = new LinkedHashMap<>(); // [rrf, thu tu xuat hien]
        Map<String, RetrievedChunk> byKey = new LinkedHashMap<>();
        Map<String, String> aliases = new HashMap<>();
        add(first, scores, byKey, aliases);
        add(second, scores, byKey, aliases);
        double maxRrf = 2.0 / (K + 1);
        List<String> keys = new ArrayList<>(scores.keySet());
        keys.sort(Comparator.<String>comparingDouble(k -> -scores.get(k)[0]).thenComparingDouble(k -> scores.get(k)[1]));
        List<RetrievedChunk> out = new ArrayList<>();
        for (String key : keys) {
            if (out.size() >= limit) {
                break;
            }
            RetrievedChunk c = byKey.get(key);
            double rrf = scores.get(key)[0];
            out.add(new Fused(c.getChunkText(), c.getSourceFile(), c.getChunkIndex(),
                    Math.round((1.0 - rrf / maxRrf) * 10000.0) / 10000.0, rrf, c.getKnowledgeBaseId()));
        }
        return out;
    }

    /**
     * K2a: gop vector + BM25 (cung kho, cung bang kb_chunks). Khac {@link #fuse}:
     * <ul>
     *   <li>khoa gop = {@link ChunkIdentity}: hai file trung ten cung so doan la hai doan khac nhau, khong gop nham;</li>
     *   <li>distance GIU khoang cach cosine that cua doan (ca hai nhanh deu tra cosine), KHONG doi sang diem RRF: nguong
     *       cua filter_relevance va so lieu thi nghiem deu la cosine.</li>
     * </ul>
     * Thu tu: diem RRF giam dan, hoa thi doan xuat hien truoc (nhanh vector truoc) - nhu eval_retrieval_combo.rrf.
     */
    public static List<RetrievedChunk> fuseKeepingDistance(List<RetrievedChunk> first, List<RetrievedChunk> second,
            int limit) {
        return fuseKeepingDistance(first, second, limit, false);
    }

    public static List<RetrievedChunk> fuseKeepingDistance(List<RetrievedChunk> first, List<RetrievedChunk> second,
            int limit, boolean retainMetadata) {
        Map<String, double[]> scores = new LinkedHashMap<>();
        Map<String, RetrievedChunk> byKey = new LinkedHashMap<>();
        // Same merge key with or without metadata: turning on a structured option (e.g. only include_location) must not
        // change which chunks BM25 fusion returns, or an ablation would mix two effects.
        Map<String, String> aliases = new HashMap<>();
        add(first, scores, byKey, aliases);
        add(second, scores, byKey, aliases);
        List<String> keys = new ArrayList<>(scores.keySet());
        keys.sort(Comparator.<String>comparingDouble(k -> -scores.get(k)[0]).thenComparingDouble(k -> scores.get(k)[1]));
        List<RetrievedChunk> out = new ArrayList<>();
        for (String key : keys.subList(0, Math.min(limit, keys.size()))) {
            RetrievedChunk c = byKey.get(key);
            out.add(retainMetadata ? c
                    : new Fused(c.getChunkText(), c.getSourceFile(), c.getChunkIndex(), c.getDistance(), scores.get(key)[0],
                            c.getKnowledgeBaseId()));
        }
        return out;
    }

    private static void add(List<RetrievedChunk> list, Map<String, double[]> scores, Map<String, RetrievedChunk> byKey,
            Map<String, String> aliases) {
        if (list == null) {
            return;
        }
        int rank = 0;
        // Mot doan xuat hien nhieu lan trong MOT danh sach chi tinh 1 lan, o hang cao nhat: neu khong diem RRF vuot
        // muc toi da 2/(K+1) va distance am.
        java.util.Set<String> seen = new java.util.HashSet<>();
        for (RetrievedChunk c : list) {
            String content = ChunkIdentity.byContent(c);
            // Nhanh thieu id (vd. graph cua ai-service cu) van nhap dung vao doan cung noi dung cua nhanh truoc.
            String key = c.getKnowledgeBaseId() == null ? aliases.getOrDefault(content, content) : ChunkIdentity.of(c);
            aliases.putIfAbsent(content, key);
            if (!seen.add(key)) {
                continue;
            }
            rank++;
            double[] s = scores.computeIfAbsent(key, k -> new double[] {0.0, scores.size()});
            s[0] += 1.0 / (K + rank);
            byKey.putIfAbsent(key, c);
        }
    }
}

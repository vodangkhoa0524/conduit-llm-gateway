package com.conduit.backendgateway.repository;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.jdbc.core.JdbcTemplate;

/**
 * TASK-75 (V5) + K3 27/12: moi ket noi cua pool phai co quet lap VA ef_search du lon. Thieu mot trong hai thi index HNSW
 * (dung chung cho moi agent, loc agent_id sau khi tim) tra thieu hoac rong khi DB co nhieu kho gan giong nhau
 * (docs/tasks/2026-12-21/log-khoa.md, "chi muc HNSW lam roi doan"). Can DB THAT nhu cac test @SpringBootTest khac.
 */
@SpringBootTest
class HnswSessionSettingsTest {

    @Autowired
    private JdbcTemplate jdbc;

    @Test
    void everyPooledConnectionUsesIterativeScanAndAWideSearch() {
        // Nap thu vien pgvector truoc de SHOW doc gia tri da kiem kieu, khong phai bien tam (placeholder).
        jdbc.queryForObject("SELECT '[1,0]'::vector <=> '[0,1]'::vector", Double.class);
        assertThat(jdbc.queryForObject("SHOW hnsw.iterative_scan", String.class)).isEqualTo("relaxed_order");
        assertThat(Integer.parseInt(jdbc.queryForObject("SHOW hnsw.ef_search", String.class)))
                .isGreaterThanOrEqualTo(400);
    }
}

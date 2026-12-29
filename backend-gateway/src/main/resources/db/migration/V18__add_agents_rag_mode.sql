-- P0.4a: che do cau hinh RAG cua agent. rag_config van luu cau hinh DAY DU cho ca hai che do.
--   automatic = he thong chon (agent tao tu V18 tro di), custom = creator tu cau hinh.
--   NULL = agent cu chua co rag_config: giu hanh vi cu, KHONG tu chuyen che do, KHONG nap lai tai lieu.
ALTER TABLE agents ADD COLUMN rag_mode varchar(16);

UPDATE agents SET rag_mode = 'custom' WHERE rag_config IS NOT NULL;

ALTER TABLE agents ADD CONSTRAINT chk_agents_rag_mode
    CHECK (rag_mode IS NULL OR rag_mode IN ('automatic', 'custom'));

SET NAMES utf8mb4;
CREATE DATABASE IF NOT EXISTS fts_score_regression;
USE fts_score_regression;
DROP TABLE IF EXISTS score_docs;
CREATE TABLE score_docs(id INT PRIMARY KEY, body LONGTEXT, body_en LONGTEXT);
INSERT INTO score_docs VALUES
 (1, '数据库 database 全文索引', 'database performance audit'),
 (2, '全文索引 全文索引 database', 'database database performance'),
 (3, '不相关的内容', 'unrelated content'),
 (4, '数据库 OceanBase', 'audit audit database'),
 (5, NULL, NULL),
 (6, '', ''),
 (7, '数据库 performance', 'the and of');
CREATE FULLTEXT INDEX score_ik ON score_docs(body) WITH PARSER ik;
CREATE FULLTEXT INDEX score_beng ON score_docs(body_en) WITH PARSER beng;
SELECT COUNT(*) FROM score_docs WHERE MATCH(body) AGAINST('数据库');
SELECT COUNT(*) FROM score_docs WHERE MATCH(body) AGAINST('数据库') > 0;
SELECT COUNT(*) FROM score_docs WHERE 0 < MATCH(body) AGAINST('数据库');
SELECT COUNT(*) FROM score_docs WHERE MATCH(body) AGAINST('数据库') > 0.01;
SELECT COUNT(*) FROM score_docs WHERE MATCH(body) AGAINST('数据库') > 100;
SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST('database performance');
SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST('the and of');
SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST('doesnotexist');
SELECT id, CAST(MATCH(body) AGAINST('数据库') AS DECIMAL(20,12))
 FROM score_docs WHERE MATCH(body) AGAINST('数据库') ORDER BY id;
SELECT id, CAST(MATCH(body_en) AGAINST('database audit') AS DECIMAL(20,12)) AS score
 FROM score_docs WHERE MATCH(body_en) AGAINST('database audit') ORDER BY score DESC, id LIMIT 3;
SELECT id, (MATCH(body_en) AGAINST('database') > 0) AS matched
 FROM score_docs ORDER BY id;
SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST('+database -unrelated' IN BOOLEAN MODE);
SELECT COUNT(*) FROM (SELECT id FROM score_docs WHERE MATCH(body) AGAINST('全文索引') LIMIT 2) t;
PREPARE score_query FROM 'SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST(''database'') > ?';
SET @threshold = 0;
EXECUTE score_query USING @threshold;
SET @threshold = 0.01;
EXECUTE score_query USING @threshold;
SET @threshold = 100;
EXECUTE score_query USING @threshold;
SET @threshold = 0;
EXECUTE score_query USING @threshold;
DEALLOCATE PREPARE score_query;
SET group_concat_max_len = 16384;
SET @many_terms = (WITH RECURSIVE terms(n) AS
 (SELECT 1000 UNION ALL SELECT n + 1 FROM terms WHERE n < 1300)
 SELECT CONCAT('database ', GROUP_CONCAT(CONCAT('missing', n) SEPARATOR ' ')) FROM terms);
PREPARE many_query FROM 'SELECT COUNT(*) FROM score_docs WHERE MATCH(body_en) AGAINST(?)';
EXECUTE many_query USING @many_terms;
DEALLOCATE PREPARE many_query;
DROP TABLE score_docs;

SET NAMES utf8mb4;
DROP DATABASE IF EXISTS fts19_sort_regression;
CREATE DATABASE fts19_sort_regression;
USE fts19_sort_regression;
CREATE TABLE strings(id INT PRIMARY KEY, txt VARCHAR(120) COLLATE utf8mb4_general_ci, n INT, z INT DEFAULT 7);
INSERT INTO strings(id,txt,n)
WITH d AS (SELECT 0 x UNION ALL SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL SELECT 4
  UNION ALL SELECT 5 UNION ALL SELECT 6 UNION ALL SELECT 7 UNION ALL SELECT 8 UNION ALL SELECT 9),
ids AS (SELECT a.x+10*b.x+100*c.x+1000*e.x AS i FROM d a,d b,d c,d e)
SELECT i,CASE MOD(i,15)
  WHEN 0 THEN '' WHEN 1 THEN ' ' WHEN 2 THEN 'abc' WHEN 3 THEN 'abc '
  WHEN 4 THEN 'AbC' WHEN 5 THEN '数据库' WHEN 6 THEN '中文分词'
  WHEN 7 THEN 'é' WHEN 8 THEN 'e' WHEN 9 THEN '😀' WHEN 10 THEN '𠀀'
  WHEN 11 THEN 'ordinary' WHEN 12 THEN CONCAT('same long prefix ',MOD(i,113))
  WHEN 13 THEN '日本語' ELSE CONCAT('other ',MOD(i,97)) END, MOD(i*37,1009)
FROM ids;
SELECT id,HEX(txt),n FROM strings ORDER BY txt,n DESC,id;
SELECT id,HEX(txt),n FROM strings ORDER BY txt DESC,n,id DESC;
SELECT id,HEX(txt),n FROM strings ORDER BY txt COLLATE utf8mb4_bin,n,id;
SELECT id,HEX(txt),n FROM strings ORDER BY BINARY txt DESC,n DESC,id;
SELECT id,HEX(txt),n FROM strings ORDER BY txt COLLATE utf8mb4_unicode_ci,n,id;
SELECT id,HEX(txt),n FROM strings ORDER BY n,txt,id;
SELECT id,HEX(txt),n FROM strings ORDER BY z,txt,n,id;
SELECT id FROM strings ORDER BY BINARY CONCAT('12345678',REVERSE(LPAD(HEX(n),4,'0'))),id DESC;
INSERT INTO strings(id,txt,n) VALUES (10000,NULL,7),(10001,NULL,2),(10002,NULL,7),(10003,CONCAT('a',CHAR(0),'b'),5);
SELECT id,HEX(txt),n FROM strings ORDER BY txt,n,id;
SELECT id,HEX(txt),n FROM strings ORDER BY txt DESC,n DESC,id;
SELECT g,id,r FROM (SELECT MOD(id,3) g,id,ROW_NUMBER() OVER(PARTITION BY MOD(id,3) ORDER BY txt DESC,n,id) r
  FROM strings) q WHERE r<=5 ORDER BY g,r;
-- More than sixteen varying fields exercises the noncached group comparator.
SELECT id FROM strings ORDER BY txt,MOD(id,2),MOD(id,3),MOD(id,5),MOD(id,7),
  MOD(id,11),MOD(id,13),MOD(id,17),MOD(id,19),MOD(id,23),MOD(id,29),MOD(id,31),
  MOD(id,37),MOD(id,41),MOD(id,43),MOD(id,47),MOD(id,53),MOD(id,59),id;
DROP DATABASE fts19_sort_regression;

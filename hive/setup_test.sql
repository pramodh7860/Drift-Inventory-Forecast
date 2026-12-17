USE drift_inventory;
CREATE TABLE IF NOT EXISTS setup_test (
    id INT,
    message STRING
);
INSERT INTO setup_test VALUES (1, 'Hive is working');
SELECT * FROM setup_test;

-- Colorectal Cancer Detection Project - MySQL Setup
-- Run this in MySQL (e.g. MySQL Workbench or command line) before starting the app.

-- Create database
CREATE DATABASE IF NOT EXISTS ct_cancer_db;
USE ct_cancer_db;

-- Create predictions table
CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    image_name VARCHAR(255),
    prediction VARCHAR(20),
    confidence DECIMAL(5,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Optional: View recent predictions
-- SELECT * FROM predictions ORDER BY created_at DESC LIMIT 10;

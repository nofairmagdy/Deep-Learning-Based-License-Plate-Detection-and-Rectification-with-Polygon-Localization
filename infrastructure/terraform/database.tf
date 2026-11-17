# Optional PostgreSQL for review records (enable_rds = true).
resource "aws_db_subnet_group" "main" {
  count      = var.enable_rds ? 1 : 0
  name       = var.name
  subnet_ids = aws_subnet.public[*].id
}

resource "aws_security_group" "db" {
  count       = var.enable_rds ? 1 : 0
  name_prefix = "${var.name}-db-"
  description = "PostgreSQL: inbound from API tasks only"
  vpc_id      = aws_vpc.main.id
  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [aws_security_group.api.id]
  }
  lifecycle { create_before_destroy = true }
}

resource "aws_db_instance" "main" {
  count                       = var.enable_rds ? 1 : 0
  identifier                  = var.name
  engine                      = "postgres"
  instance_class              = var.rds_instance_class
  allocated_storage           = 20
  storage_encrypted           = true
  db_name                     = "alpr"
  username                    = "alpr"
  manage_master_user_password = true # password lives in Secrets Manager, never in state as plain text
  db_subnet_group_name        = aws_db_subnet_group.main[0].name
  vpc_security_group_ids      = [aws_security_group.db[0].id]
  publicly_accessible         = false
  backup_retention_period     = 7
  deletion_protection         = true
  skip_final_snapshot         = false
  final_snapshot_identifier   = "${var.name}-final"
}

"""
Logging configuration for Lung Cancer Classification system.
Provides comprehensive logging with file and console handlers.
"""
import os
import sys
import logging
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from pathlib import Path
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for console."""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Add color to level name
        record.levelname = f"{log_color}{record.levelname}{reset}"
        record.msg = f"{log_color}{record.msg}{reset}"
        
        return super().format(record)


def setup_logging(
    name: str = "lung_cancer",
    log_dir: str = "logs",
    level: str = "INFO",
    console: bool = True,
    file: bool = True,
    rotation: str = "size"  # "size" or "time"
) -> logging.Logger:
    """
    Setup comprehensive logging configuration.
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level
        console: Enable console output
        file: Enable file output
        rotation: Log rotation type ("size" or "time")
        
    Returns:
        Configured logger
    """
    # Create logs directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Get logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler with colors
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        
        console_format = ColoredFormatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
    
    # File handler with rotation
    if file:
        log_file = log_path / f"{name}.log"
        
        if rotation == "size":
            # Rotate when file reaches 10MB, keep 5 backups
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=10*1024*1024,
                backupCount=5,
                encoding='utf-8'
            )
        else:
            # Rotate daily, keep 30 days
            file_handler = TimedRotatingFileHandler(
                log_file,
                when='midnight',
                interval=1,
                backupCount=30,
                encoding='utf-8'
            )
        
        file_handler.setLevel(logging.DEBUG)
        
        file_format = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
        
        # Separate error log
        error_log = log_path / f"{name}_error.log"
        error_handler = RotatingFileHandler(
            error_log,
            maxBytes=5*1024*1024,
            backupCount=3,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_format)
        logger.addHandler(error_handler)
    
    return logger


def get_logger(name: str = "lung_cancer") -> logging.Logger:
    """Get or create a logger instance."""
    logger = logging.getLogger(name)
    
    # Initialize if no handlers
    if not logger.handlers:
        logger = setup_logging(name)
    
    return logger


class LoggerMixin:
    """Mixin class to add logging capabilities."""
    
    @property
    def logger(self) -> logging.Logger:
        if not hasattr(self, '_logger'):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger


# Training metrics logger
class MetricsLogger:
    """Logger for training metrics with structured output."""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        self.logger = get_logger("metrics")
        
        # Write header
        with open(self.metrics_file, 'w') as f:
            f.write("timestamp,epoch,phase,loss,accuracy,precision,recall,f1\n")
    
    def log_epoch(
        self,
        epoch: int,
        phase: str,
        loss: float,
        accuracy: float,
        precision: float = None,
        recall: float = None,
        f1: float = None
    ):
        """Log epoch metrics."""
        timestamp = datetime.now().isoformat()
        
        # Console log
        self.logger.info(
            f"Epoch {epoch:3d} [{phase:5s}] | "
            f"Loss: {loss:.4f} | Acc: {accuracy:.2f}%"
        )
        
        # File log
        with open(self.metrics_file, 'a') as f:
            f.write(
                f"{timestamp},{epoch},{phase},{loss:.6f},{accuracy:.4f},"
                f"{precision or ''},{recall or ''},{f1 or ''}\n"
            )
    
    def log_prediction(
        self,
        image_path: str,
        predicted_class: str,
        confidence: float,
        processing_time: float
    ):
        """Log prediction event."""
        self.logger.info(
            f"Prediction | {predicted_class} ({confidence*100:.1f}%) | "
            f"{processing_time:.2f}ms | {image_path}"
        )


# Global logger instance
_global_logger = None


def init_global_logger(**kwargs) -> logging.Logger:
    """Initialize global logger."""
    global _global_logger
    _global_logger = setup_logging(**kwargs)
    return _global_logger


def log_info(msg: str):
    """Log info message."""
    get_logger().info(msg)


def log_warning(msg: str):
    """Log warning message."""
    get_logger().warning(msg)


def log_error(msg: str):
    """Log error message."""
    get_logger().error(msg)


def log_debug(msg: str):
    """Log debug message."""
    get_logger().debug(msg)


if __name__ == "__main__":
    # Test logging
    logger = setup_logging("test", level="DEBUG")
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")
    
    print("\n✅ Logging test complete!")

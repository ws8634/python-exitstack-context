import time
import logging
import threading
import tracemalloc
from contextlib import contextmanager, ExitStack
from typing import Any, Callable, Optional, Dict, List

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SafeFileContext:
    def __init__(self, file_path: str, mode: str = 'r', encoding: str = 'utf-8'):
        self.file_path = file_path
        self.mode = mode
        self.encoding = encoding
        self.file = None
        logger.info(f"[SafeFileContext] 准备打开文件: {file_path}, 模式: {mode}")

    def __enter__(self):
        logger.info(f"[SafeFileContext] 进入上下文，打开文件: {self.file_path}")
        self.file = open(self.file_path, self.mode, encoding=self.encoding)
        logger.info(f"[SafeFileContext] 文件已成功打开: {self.file_path}")
        return self.file

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger.info(f"[SafeFileContext] 退出上下文，准备关闭文件: {self.file_path}")
        if self.file:
            self.file.close()
            logger.info(f"[SafeFileContext] 文件已关闭: {self.file_path}")
        if exc_type:
            logger.error(f"[SafeFileContext] 捕获到异常: {exc_type.__name__}: {exc_val}")
        return False


class TimerContext:
    def __init__(self, name: str = "Timer"):
        self.name = name
        self.start_time = None
        self.end_time = None
        logger.info(f"[TimerContext] 创建计时器: {name}")

    def __enter__(self):
        self.start_time = time.perf_counter()
        logger.info(f"[TimerContext] 计时器 {self.name} 开始计时")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        elapsed = self.end_time - self.start_time
        logger.info(f"[TimerContext] 计时器 {self.name} 结束，耗时: {elapsed:.6f} 秒")
        if exc_type:
            logger.error(f"[TimerContext] 执行期间发生异常: {exc_type.__name__}: {exc_val}")
        return False

    @property
    def elapsed(self):
        if self.start_time is None:
            return 0
        if self.end_time is None:
            return time.perf_counter() - self.start_time
        return self.end_time - self.start_time


class ExceptionHandlerContext:
    def __init__(self, name: str = "ExceptionHandler", reraise: bool = False,
                 callback: Optional[Callable] = None):
        self.name = name
        self.reraise = reraise
        self.callback = callback
        self.exceptions: List[Exception] = []
        logger.info(f"[ExceptionHandlerContext] 创建异常处理器: {name}")

    def __enter__(self):
        logger.info(f"[ExceptionHandlerContext] 进入异常保护上下文: {self.name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            exception_info = {
                'type': exc_type.__name__,
                'value': str(exc_val),
                'traceback': exc_tb
            }
            self.exceptions.append(exc_val)
            logger.error(f"[ExceptionHandlerContext] {self.name} 捕获异常: {exc_type.__name__}: {exc_val}")

            if self.callback:
                try:
                    self.callback(exception_info)
                    logger.info(f"[ExceptionHandlerContext] 异常回调已执行")
                except Exception as e:
                    logger.error(f"[ExceptionHandlerContext] 回调执行失败: {e}")

            return not self.reraise
        return False


class ThreadLockContext:
    def __init__(self, lock: Optional[threading.Lock] = None, timeout: float = -1):
        self.lock = lock if lock else threading.Lock()
        self.timeout = timeout
        self.acquired = False
        logger.info(f"[ThreadLockContext] 创建线程锁上下文，超时设置: {timeout}s")

    def __enter__(self):
        logger.info(f"[ThreadLockContext] 尝试获取锁...")
        self.acquired = self.lock.acquire(timeout=self.timeout)
        if self.acquired:
            logger.info(f"[ThreadLockContext] 锁获取成功")
        else:
            logger.warning(f"[ThreadLockContext] 锁获取超时")
        return self.lock

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.acquired:
            self.lock.release()
            logger.info(f"[ThreadLockContext] 锁已释放")
        if exc_type:
            logger.error(f"[ThreadLockContext] 执行期间异常: {exc_type.__name__}: {exc_val}")
        return False


class DatabaseConnection:
    def __init__(self, conn_id: int):
        self.conn_id = conn_id
        self.is_connected = False
        logger.info(f"[DatabaseConnection] 创建连接对象 #{conn_id}")

    def connect(self):
        logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 正在建立连接...")
        time.sleep(0.1)
        self.is_connected = True
        logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 已成功建立")
        return self

    def close(self):
        logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 正在关闭...")
        self.is_connected = False
        logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 已关闭")

    def execute(self, query: str):
        if not self.is_connected:
            raise ConnectionError("连接未建立")
        logger.info(f"[DatabaseConnection] 连接 #{self.conn_id} 执行查询: {query}")
        time.sleep(0.05)
        return f"Result for: {query}"


class DatabaseConnectionPool:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, max_connections: int = 5):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, max_connections: int = 5):
        if hasattr(self, '_initialized') and self._initialized:
            return
        self.max_connections = max_connections
        self._pool: List[DatabaseConnection] = []
        self._available: List[DatabaseConnection] = []
        self._in_use: Dict[int, DatabaseConnection] = {}
        self._next_id = 1
        self._initialized = True
        logger.info(f"[DatabaseConnectionPool] 创建连接池，最大连接数: {max_connections}")

    def _create_connection(self) -> DatabaseConnection:
        if len(self._pool) >= self.max_connections:
            raise RuntimeError("连接池已满")
        conn = DatabaseConnection(self._next_id)
        self._next_id += 1
        self._pool.append(conn)
        logger.info(f"[DatabaseConnectionPool] 创建新连接 #{conn.conn_id}，池大小: {len(self._pool)}")
        return conn

    def acquire(self) -> DatabaseConnection:
        logger.info(f"[DatabaseConnectionPool] 请求获取连接，可用: {len(self._available)}, 已用: {len(self._in_use)}")

        if self._available:
            conn = self._available.pop()
            logger.info(f"[DatabaseConnectionPool] 复用连接 #{conn.conn_id}")
        else:
            if len(self._pool) < self.max_connections:
                conn = self._create_connection()
                conn.connect()
            else:
                raise RuntimeError("没有可用的连接")

        self._in_use[conn.conn_id] = conn
        logger.info(f"[DatabaseConnectionPool] 连接 #{conn.conn_id} 已分配，当前使用中: {len(self._in_use)}")
        return conn

    def release(self, conn: DatabaseConnection):
        if conn.conn_id in self._in_use:
            del self._in_use[conn.conn_id]
            self._available.append(conn)
            logger.info(f"[DatabaseConnectionPool] 连接 #{conn.conn_id} 已归还，可用: {len(self._available)}")
        else:
            logger.warning(f"[DatabaseConnectionPool] 尝试归还不属于当前池的连接 #{conn.conn_id}")


class DatabaseConnectionContext:
    def __init__(self, pool: Optional[DatabaseConnectionPool] = None):
        self.pool = pool if pool else DatabaseConnectionPool()
        self.connection = None
        logger.info(f"[DatabaseConnectionContext] 创建数据库连接上下文")

    def __enter__(self):
        logger.info(f"[DatabaseConnectionContext] 从连接池获取连接...")
        self.connection = self.pool.acquire()
        logger.info(f"[DatabaseConnectionContext] 连接获取成功，连接ID: {self.connection.conn_id}")
        return self.connection

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger.info(f"[DatabaseConnectionContext] 准备归还连接...")
        if self.connection:
            self.pool.release(self.connection)
            logger.info(f"[DatabaseConnectionContext] 连接已归还")
        if exc_type:
            logger.error(f"[DatabaseConnectionContext] 执行期间异常: {exc_type.__name__}: {exc_val}")
        return False


class MemoryMonitorContext:
    def __init__(self, name: str = "MemoryMonitor"):
        self.name = name
        self.start_mem = None
        self.end_mem = None
        logger.info(f"[MemoryMonitorContext] 创建内存监控: {name}")

    def __enter__(self):
        tracemalloc.start()
        self.start_mem = tracemalloc.get_traced_memory()
        logger.info(f"[MemoryMonitorContext] {self.name} 开始监控，当前内存: {self.start_mem[0] / 1024:.2f} KB")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak = tracemalloc.get_traced_memory()[1] if hasattr(tracemalloc, 'get_traced_memory') else 0
        logger.info(f"[MemoryMonitorContext] {self.name} 结束监控")
        logger.info(f"[MemoryMonitorContext] 起始内存: {self.start_mem[0] / 1024:.2f} KB")
        logger.info(f"[MemoryMonitorContext] 结束内存: {self.end_mem[0] / 1024:.2f} KB")
        logger.info(f"[MemoryMonitorContext] 内存变化: {(self.end_mem[0] - self.start_mem[0]) / 1024:.2f} KB")
        return False

    @property
    def current_memory(self):
        return tracemalloc.get_traced_memory()[0]


@contextmanager
def timer_context(name: str = "Timer"):
    start = time.perf_counter()
    logger.info(f"[timer_context] {name} 开始 (生成器方式)")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info(f"[timer_context] {name} 结束，耗时: {elapsed:.6f} 秒")


@contextmanager
def safe_logger(name: str = "LoggerContext"):
    logger.info(f"[safe_logger] {name} 上下文开始")
    try:
        yield
    except Exception as e:
        logger.error(f"[safe_logger] {name} 捕获异常: {type(e).__name__}: {e}")
        raise
    finally:
        logger.info(f"[safe_logger] {name} 上下文结束")


class NestedContextManager:
    def __init__(self, name: str = "Nested"):
        self.name = name
        self.stack = ExitStack()
        logger.info(f"[NestedContextManager] 创建多层上下文管理器: {name}")

    def __enter__(self):
        logger.info(f"[NestedContextManager] {self.name} 进入上下文，准备管理多个上下文...")
        return self.stack

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger.info(f"[NestedContextManager] {self.name} 退出上下文，清理所有资源...")
        return self.stack.__exit__(exc_type, exc_val, exc_tb)

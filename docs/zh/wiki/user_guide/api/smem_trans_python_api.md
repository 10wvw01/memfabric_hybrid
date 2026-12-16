# Transfer（TRANS）

## 公共接口

### 1. 初始化/退出函数

#### initialize

初始化运行环境。

```python
def initialize(flags = 0) -> int
```

|参数/返回值|含义|
|-|-|
|flags|int类型，预留参数|
|返回值|成功返回0，其他为错误码|

#### uninitialize

退出运行环境。

```python
def uninitialize()
```

### 2. 创建config store对象

#### create_config_store

创建config store对象。

```python
def create_config_store(store_url: str) -> int
```

|参数/返回值|含义|
|-|-|
|store_url|业务面地址，格式支持 `tcp://ip:port`、`etcd://ip:port`、`etcd://ip:port#instanceId`（etcd 多集群隔离）；为空时不创建 config store|
|返回值|成功返回0，其他为错误码|

### 3. 日志设置

#### set_log_level

设置日志打印级别。

```python
def set_log_level(level)
```

|参数/返回值|含义|
|-|-|
|level|int类型，日志级别，0-debug 1-info 2-warn 3-error|
|返回值|成功返回0，其他为错误码|

#### set_extern_logger

设置自定义日志函数。

```python
def set_extern_logger(log_fn:Callable[[int, str], None]) -> int
```

|参数/返回值|含义|
|-|-|
|log_fn|函数指针|
|level|日志级别，0-debug 1-info 2-warn 3-error|
|message|日志内容|
|返回值|成功返回0，其他为错误码|

### 4. 安全证书设置

#### set_conf_store_tls_key

注册Python解密处理程序。

```python
def set_conf_store_tls_key(tls_pk, tls_pk_pw, py_decrypt_func:Callable[[str], str]) -> int
```

|参数/返回值|含义|
|-|-|
|tls_pk|私钥|
|tls_pk_pw|私钥口令|
|py_decrypt_func|口令解密函数|
|返回值|成功返回0，其他为错误码|

#### set_conf_store_tls

设置配置存储的TLS信息。

```python
def set_conf_store_tls(enable, tls_info) -> int
```

|参数/返回值|含义|
|-|-|
|enable(boolean)|是否启用配置存储的TLS|
|tls_info(str)|TLS配置字符串|
|返回值|成功时返回零，出错时返回非零值|

### 5. 错误信息获取/清理

#### get_last_err_msg

获取最后一条错误信息。

```python
def get_last_err_msg() -> str
```

|参数/返回值|含义|
|-|-|
|返回值|错误信息|

#### get_and_clear_last_err_msg

获取最后一条错误信息并清空所有错误信息。

```python
def get_and_clear_last_err_msg() -> str
```

|参数/返回值|含义|
|-|-|
|返回值|错误信息|

## TRANSFER接口

### 1. 常用类型

#### TransferEngine类

```python
class TransferEngine:
    def __init__(self):
    def initialize(store_url: str, session_id: str, role: str, device_id: int, data_op_type = TransDataOpType.SDMA, store_server_role = "Decode", nic = "") -> int:
    def get_rpc_port() -> int:
    def transfer_sync_write(dest_session: str, buffer, peer_buffer, length, flags = 0) -> int:
    def batch_transfer_sync_write(dest_session: str, buffers, peer_buffers, lengths, flags = 0) -> int:
    def transfer_async_write_submit(dest_session: str, buffer, peer_buffer, length, stream, flags = 0) -> int:
    def transfer_async_read_submit(dest_session: str, buffer, peer_buffer, length, stream, flags = 0) -> int:
    def register_memory(buffer_addr, capacity) -> int:
    def unregister_memory(buffer_addr) -> int:
    def batch_register_memory(buffer_addrs, capacities) -> int:
    def transfer_sync_read(dest_session: str, buffer, peer_buffer, length, flags = 0) -> int:
    def batch_transfer_sync_read(dest_session: str, buffers, peer_buffers, lengths, flags = 0) -> int:
    def batch_transfer_async_write_submit(dest_session: str, buffers, peer_buffers, lengths, stream, flags = 0) -> int:
    def batch_transfer_async_read_submit(dest_session: str, buffers, peer_buffers, lengths, stream, flags = 0) -> int:
    def batch_transfer_copy(dest_session: str, buffers, peer_buffers, lengths, opcode, flags = 0) -> int:
    def batch_transfer_status_query(batch_id, flags = 0):
    def destroy() -> None:
    def unInitialize() -> None:
```

|属性|含义|
|-|-|
|initialize方法|TRANS配置初始化，成功返回0，其他为错误码|
|initialize参数store_url|兼容参数，当前版本不再生效：config store协议固定为tcp，且由本实例按`session_id`自行创建，对端发现只依赖各实例的`session_id`|
|initialize参数session_id|该TRANS实例的唯一标识，同时也是本实例内部config store的监听地址。支持`ip:port`（指定侦听端口）或`ip`/`ip:0`（由initialize自动选择可用端口，需在initialize后调用get_rpc_port获取真实端口）|
|initialize参数role|当前进程的角色|
|initialize参数device_id|当前设备的唯一标识|
|initialize参数data_op_type|数据传输操作类型，默认 TransDataOpType.SDMA；纯 SDMA 不支持注册外部 HOST 内存。|
|initialize参数store_server_role|兼容参数，当前版本不再生效（任意取值均不影响初始化）|
|initialize参数nic|host_rdma场景使用的网卡地址，默认空串|
|get_rpc_port方法|返回initialize中实际侦听的端口号（`int`）。**必须在initialize成功后调用**，否则返回`0`并打印WARN。端口范围由环境变量`MF_CONFIG_STORE_PORT_START`/`MF_CONFIG_STORE_PORT_END`控制（默认`9000`~`65535`）。|
|transfer_sync_write方法|同步写接口，成功返回0，其他为错误码|
|transfer_sync_write参数dest_session|目的TRANS实例对应的标识|
|transfer_sync_write参数buffer|源地址的起始地址指针|
|transfer_sync_write参数peer_buffer|目的地址的起始地址指针|
|transfer_sync_write参数length|传输数据大小|
|transfer_sync_write参数flags|标记位，默认0|
|transfer_async_write_submit方法|异步写任务提交接口，相比于transfer_sync_write增加了入参stream，成功返回0，其他为错误码。当前异步提交接口仅支持 TransDataOpType.SDMA；提交后调用方必须在销毁 stream 前同步该 stream。|
|transfer_async_write_submit参数stream|需要提交到的acl.rt.stream|
|transfer_async_read_submit方法|异步读任务提交接口，仅支持 TransDataOpType.SDMA；成功返回0，其他为错误码。提交后须同步 stream，再读取目标或释放资源。|
|transfer_async_read_submit参数stream|需要提交到的acl.rt.stream|
|batch_transfer_sync_write方法|批量同步写接口，成功返回0，其他为错误码|
|batch_transfer_sync_write参数dest_session|目的TRANS实例对应的标识|
|batch_transfer_sync_write参数buffer|源地址的起始地址指针列表|
|batch_transfer_sync_write参数peer_buffers|目的地址的起始地址指针列表|
|batch_transfer_sync_write参数lengths|传输数据大小列表|
|batch_transfer_sync_write参数flags|标记位，默认0|
|register_memory方法|注册内存，成功返回0，其他为错误码|
|register_memory参数buffer_addr|注册地址的起始地址指针|
|register_memory参数capacity|注册地址大小|
|unregister_memory方法|注销内存，成功返回0，其他为错误码。当前实现为兼容性注销调用，成功返回不作为底层物理注册资源已经释放的证明；调用方仍须持有 buffer 至 destroy、unInitialize 完成。|
|unregister_memory参数buffer_addr|注销地址的起始地址指针|
|batch_register_memory方法|批量注册内存，成功返回0，其他为错误码|
|batch_register_memory参数buffer_addrs|批量注册地址的起始地址指针列表|
|batch_register_memory参数capacities|批量注册地址大小列表|
|destroy方法|销毁TRANS实例|
|unInitialize方法|TRANS退出|
|transfer_sync_read方法|同步读接口，成功返回0，其他为错误码|
|transfer_sync_read参数dest_session|目的TRANS实例对应的标识|
|transfer_sync_read参数buffer|本地用于接收读取数据的起始地址指针|
|transfer_sync_read参数peer_buffer|远端待读取数据的起始地址指针|
|transfer_sync_read参数length|传输数据大小|
|transfer_sync_read参数flags|标记位，默认0|
|batch_transfer_sync_read方法|批量同步读接口|
|batch_transfer_sync_read参数dest_session|目的TRANS实例对应的标识|
|batch_transfer_sync_read参数buffers|本地接收数据指针列表|
|batch_transfer_sync_read参数peer_buffers|远端数据指针列表|
|batch_transfer_sync_read参数lengths|传输数据大小列表|
|batch_transfer_sync_read参数flags|标记位，默认0|
|batch_transfer_async_write_submit方法|批量异步写提交接口。当前异步提交接口仅支持 TransDataOpType.SDMA；提交后调用方必须在销毁 stream 前同步该 stream。|
|batch_transfer_async_write_submit参数dest_session|目的TRANS实例对应的标识|
|batch_transfer_async_write_submit参数buffers|源地址指针列表|
|batch_transfer_async_write_submit参数peer_buffers|目的地址指针列表|
|batch_transfer_async_write_submit参数lengths|传输数据大小列表|
|batch_transfer_async_write_submit参数stream|需要提交到的acl.rt.stream|
|batch_transfer_async_write_submit参数flags|标记位，默认0|
|batch_transfer_async_read_submit方法|批量异步读提交接口。当前异步提交接口仅支持 TransDataOpType.SDMA；提交后调用方必须在销毁 stream 前同步该 stream。|
|batch_transfer_async_read_submit参数dest_session|目的TRANS实例对应的标识|
|batch_transfer_async_read_submit参数buffers|本地接收数据指针列表|
|batch_transfer_async_read_submit参数peer_buffers|远端数据指针列表|
|batch_transfer_async_read_submit参数lengths|传输数据大小列表|
|batch_transfer_async_read_submit参数stream|需要提交到的acl.rt.stream|
|batch_transfer_async_read_submit参数flags|标记位，默认0|
|batch_transfer_copy方法|提交异步批量拷贝任务，读/写由`opcode`区分。提交成功返回大于0的batch id，失败返回负错误码；任务由内部后台线程执行，完成状态用`batch_transfer_status_query`查询|
|batch_transfer_copy参数dest_session|目的TRANS实例对应的标识|
|batch_transfer_copy参数buffers|写时为源地址指针列表；读时为本地接收数据指针列表|
|batch_transfer_copy参数peer_buffers|写时为目的地址指针列表；读时为远端数据指针列表|
|batch_transfer_copy参数lengths|传输数据大小列表|
|batch_transfer_copy参数opcode|拷贝方向，取值`TransferOpcode.Read`或`TransferOpcode.Write`|
|batch_transfer_copy参数flags|标记位，默认0|
|batch_transfer_status_query方法|查询异步批量拷贝任务状态，返回`(query_rc, copy_rc)`：`query_rc`为本次查询的返回码，`copy_rc`为拷贝任务的最终结果，仅在查到任务已结束时才有值（`None`表示仍在执行）。任务完成后即从内部状态表移除，同一个batch id只能查询到一次完成结果|
|batch_transfer_status_query参数batch_id|batch_transfer_copy返回的任务标识|
|batch_transfer_status_query参数flags|标记位，默认0|

`batch_transfer_status_query`的几种返回情况：

|返回值|含义|
|-|-|
|`(0, None)`|查询成功，拷贝仍在运行，可继续轮询|
|`(0, 0)`|查询成功，拷贝已完成且成功|
|`(0, copy_error)`|查询成功，拷贝任务已失败，`copy_error`为错误码|
|`(query_error, None)`|查询失败，例如batch id不存在或已被查询过|

#### TransDataOpType枚举类

```python
class TransDataOpType(Enum):
    SDMA
    HOST_RDMA
    DEVICE_RDMA
    DEVICE_URMA
```

#### TransferOpcode枚举类

`batch_transfer_copy`的拷贝方向，`Read`表示从对端读取到本地，`Write`表示将本地数据写入对端。

```python
class TransferOpcode(Enum):
    Read
    Write
```
